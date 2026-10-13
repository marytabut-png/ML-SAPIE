# ml_sapie/src/ml/models.py

import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from ngboost import NGBRegressor
from ngboost.distns import Normal
from pathlib import Path # Added import
from ..plotting.plots import plot_parity # Added import
from .ood_uncertainty import OODUncertainty  # OOD-aware uncertainty add-on

# Optional advanced ML libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Install with: pip install xgboost")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logging.warning("CatBoost not available. Install with: pip install catboost or conda install -c conda-forge catboost")

try:
    from mapie.regression import MapieRegressor
    MAPIE_AVAILABLE = True
except ImportError:
    MAPIE_AVAILABLE = False
    logging.warning("MAPIE not available. Install with: pip install mapie")

logger = logging.getLogger(__name__)

class StabilityPredictor:
    """Ensemble of ML models for predicting stability with uncertainty quantification"""

    def __init__(self, ml_config):
        self.ml_config = ml_config
        self.models = {}
        self.mapie_models = {}  # Store MAPIE-wrapped models for uncertainty
        self.feature_importance = {}
        self.training_scores = {}
        # --- calibrated / OOD-aware uncertainty state (fitted in train_models) ---
        self.conformal_q = None      # multiplier on base uncertainty for target coverage
        self.ood = None              # OODUncertainty instance (distance-to-manifold)
        self.y_train_min = None      # training target range, for extrapolation gating
        self.y_train_max = None
        self._initialize_models()

    def _initialize_models(self):
        """Initialize only the selected ML models"""
        all_models = {
            'rf': RandomForestRegressor(
                n_estimators=self.ml_config.get("rf_n_estimators", 100),
                random_state=self.ml_config.get("random_state", 42),
                n_jobs=self.ml_config.get("n_jobs", -1)
            ),
            'gb': GradientBoostingRegressor(
                n_estimators=100,
                random_state=self.ml_config.get("random_state", 42)
            ),
            'nn': make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=self.ml_config.get("nn_hidden_layers", (256, 128, 64)),
                    activation='relu',
                    solver='adam',
                    learning_rate_init=0.001,
                    alpha=0.0005,
                    max_iter=3000,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=self.ml_config.get("random_state", 42)
                )
            ),
            'gpr': make_pipeline(
                StandardScaler(),
                GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0, (1e-3, 1e7)) * RBF(1.0, (1e-3, 1e6)),
                    random_state=self.ml_config.get("random_state", 42),
                    n_restarts_optimizer=15,
                    alpha=1e-6,
                    normalize_y=True
                )
            ),
            'ngb': NGBRegressor(
                Dist=Normal,
                n_estimators=500,
                learning_rate=0.01,
                random_state=self.ml_config.get("random_state", 42),
                verbose=False
            ),
        }
        
        # Optional XGBoost model
        if XGBOOST_AVAILABLE:
            all_models['xgb'] = xgb.XGBRegressor(
                n_estimators=self.ml_config.get("xgb_n_estimators", 100),
                random_state=self.ml_config.get("random_state", 42),
                n_jobs=self.ml_config.get("n_jobs", -1),
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                verbosity=0
            )

        # Optional CatBoost model
        if CATBOOST_AVAILABLE:
            all_models['cb'] = CatBoostRegressor(
                n_estimators=self.ml_config.get("cb_n_estimators", 300),
                learning_rate=0.1,
                depth=6,
                random_state=self.ml_config.get("random_state", 42),
                verbose=False
            )

        # Filter by selected_models
        self.models = {
            name: model for name, model in all_models.items()
            if name in self.ml_config.get("models", [])
        }

        logger.info(f"Using {len(self.models)} selected model(s): {list(self.models.keys())}")

    def train_models(self, X, y, output_dir: Path = None, target_name: str = "Target"):
        """Train all models and store performance"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.ml_config.get("test_size", 0.2), random_state=self.ml_config.get("random_state", 42)
        )

        for name, model in list(self.models.items()):
            logger.info(f"Training {name} model...")
            if name == "gpr" and len(X_train) > 2000:
                logger.warning("Skipping GPR: dataset too large for efficient training.")
                continue
            try:
                with warnings.catch_warnings():
                    if name == "gpr":
                        warnings.filterwarnings("ignore", category=ConvergenceWarning)

                    model.fit(X_train, y_train)

                    y_train_pred = model.predict(X_train)
                    
                    if name == "ngb":
                        dist = model.pred_dist(X_test)
                        y_test_pred = dist.loc  # mean predictions
                        y_test_std = dist.scale  # std dev (uncertainty)
                    else:
                        y_test_pred = model.predict(X_test)


                    cv_scores = cross_val_score(
                        model, X_train, y_train,
                        cv=self.ml_config.get("cv_folds", 5),
                        scoring='r2',
                        n_jobs=self.ml_config.get("n_jobs", -1)
                    )

                    self.training_scores[name] = {
                        'train_r2': r2_score(y_train, y_train_pred),
                        'test_r2': r2_score(y_test, y_test_pred),
                        'train_mae': mean_absolute_error(y_train, y_train_pred),
                        'test_mae': mean_absolute_error(y_test, y_test_pred),
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std()
                    }

                    self._store_feature_importance(name, model)
                    
                    # Wrap with MAPIE for uncertainty quantification
                    if MAPIE_AVAILABLE and name not in ['gpr', 'nn']:  # GPR and NN have built-in uncertainty
                        try:
                            mapie_model = MapieRegressor(
                                estimator=model,
                                method='naive',
                                cv=5
                            )
                            mapie_model.fit(X_train, y_train)
                            self.mapie_models[name] = mapie_model
                            logger.info(f"MAPIE wrapper fitted for {name}")
                        except Exception as mapie_err:
                            logger.warning(f"Could not fit MAPIE for {name}: {mapie_err}")
                    
                    if output_dir:
                        plot_parity(y_test, y_test_pred, name, target_name, output_dir)

                    logger.info(
                        f"{name}: Test R² = {self.training_scores[name]['test_r2']:.3f}, "
                        f"MAE = {self.training_scores[name]['test_mae']:.3f}, "
                        f"CV = {cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
                    )

            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                self.models.pop(name)

        logger.info(f"Finished training {len(self.models)} models.")
        
        # Compute ensemble metrics (average of all trained models)
        if len(self.models) > 1:
            try:
                ensemble_train_preds = []
                ensemble_test_preds = []
                
                for name, model in self.models.items():
                    y_train_pred = model.predict(X_train)
                    if name == "ngb":
                        dist = model.pred_dist(X_test)
                        y_test_pred = dist.loc
                    else:
                        y_test_pred = model.predict(X_test)
                    
                    ensemble_train_preds.append(y_train_pred)
                    ensemble_test_preds.append(y_test_pred)
                
                # Average predictions
                ensemble_train_preds = np.mean(ensemble_train_preds, axis=0)
                ensemble_test_preds = np.mean(ensemble_test_preds, axis=0)
                
                # Compute CV for ensemble (average CV scores from individual models)
                ensemble_cv_scores = np.array([self.training_scores[name]['cv_mean'] for name in self.models.keys()])
                
                self.training_scores['ensemble'] = {
                    'train_r2': r2_score(y_train, ensemble_train_preds),
                    'test_r2': r2_score(y_test, ensemble_test_preds),
                    'train_mae': mean_absolute_error(y_train, ensemble_train_preds),
                    'test_mae': mean_absolute_error(y_test, ensemble_test_preds),
                    'cv_mean': ensemble_cv_scores.mean(),
                    'cv_std': ensemble_cv_scores.std()
                }
                
                if output_dir:
                    plot_parity(y_test, ensemble_test_preds, 'ensemble', target_name, output_dir)
                
                logger.info(
                    f"ensemble: Test R² = {self.training_scores['ensemble']['test_r2']:.3f}, "
                    f"MAE = {self.training_scores['ensemble']['test_mae']:.3f}, "
                    f"CV = {self.training_scores['ensemble']['cv_mean']:.3f} ± {self.training_scores['ensemble']['cv_std']:.3f}"
                )
            except Exception as e:
                logger.warning(f"Could not compute ensemble metrics: {e}")

        # ------------------------------------------------------------------
        # Calibrate uncertainty: (1) conformal multiplier so the base ensemble
        # uncertainty achieves target coverage on the held-out test set, and
        # (2) an OOD distance term that grows when the RandomForest tree-spread
        # COLLAPSES out-of-distribution (the failure mode that made generated
        # candidates "confidently wrong" by 5-11 eV with ~0.1 eV uncertainty).
        # Both are optional and fully guarded; if anything fails the predictor
        # falls back to the previous behaviour.
        # ------------------------------------------------------------------
        try:
            self.y_train_min = float(np.min(y_train))
            self.y_train_max = float(np.max(y_train))
            target_cov = float(self.ml_config.get("uncertainty_target_coverage", 0.90))

            base_pred, base_unc = self.predict_ensemble(X_test, return_uncertainty=True)
            base_unc = np.asarray(base_unc, dtype=float)
            test_abs_err = np.abs(np.asarray(base_pred) - np.asarray(y_test))
            # Conformal: smallest q with coverage >= target on |err| <= q*unc.
            safe = base_unc > 1e-9
            if safe.sum() >= 10:
                ratios = test_abs_err[safe] / base_unc[safe]
                self.conformal_q = float(np.quantile(ratios, target_cov))
                logger.info(f"Uncertainty conformal multiplier q={self.conformal_q:.2f} "
                            f"(target coverage {target_cov:.0%})")

            # Fit OOD term on training features using ensemble holdout errors as
            # the calibration signal (train-set OOB-style errors approximated by
            # predictions on X_train).
            if self.ml_config.get("enable_ood_uncertainty", True):
                train_pred = self.predict_ensemble(X_train)
                train_abs_err = np.abs(np.asarray(train_pred) - np.asarray(y_train))
                self.ood = OODUncertainty(
                    n_components=int(self.ml_config.get("ood_pca_components", 40)),
                    k=int(self.ml_config.get("ood_k_neighbors", 5)),
                    random_state=self.ml_config.get("random_state", 42),
                ).fit(np.asarray(X_train), train_abs_err)
        except Exception as e:
            logger.warning(f"Uncertainty calibration / OOD fit skipped: {e}")

    def _store_feature_importance(self, name, model):
        """Extract feature importance from models where possible"""
        if hasattr(model, 'feature_importances_'):
            self.feature_importance[name] = model.feature_importances_
        elif hasattr(model, 'coef_'):
            coef = model.coef_
            self.feature_importance[name] = np.abs(coef) if isinstance(coef, np.ndarray) else [abs(c) for c in coef]

    def predict_ensemble(self, X, return_uncertainty=False):
        """Predict using the ensemble (mean) and optionally return uncertainty via MAPIE"""
        if not self.models:
            raise ValueError("No trained models available")

        predictions, uncertainties = [], []

        for name, model in self.models.items():
            try:
                # Use MAPIE wrapper if available for better uncertainty
                if name in self.mapie_models and return_uncertainty:
                    try:
                        y_pred, y_interval = self.mapie_models[name].predict(X, alpha=0.1)  # 90% confidence
                        predictions.append(y_pred)
                        # Uncertainty = half the 90% CI interval width
                        interval_width = y_interval[:, 1] - y_interval[:, 0]
                        uncertainty_scaled = interval_width / 2
                        uncertainties.append(uncertainty_scaled)
                        logger.debug(f"Using MAPIE predictions for {name}")
                        continue
                    except Exception as mapie_err:
                        logger.debug(f"MAPIE prediction failed for {name}: {mapie_err}, falling back to standard")
                
                # Fallback: standard uncertainty estimation
                if name == 'gpr' and return_uncertainty:
                    pred, std = model.predict(X, return_std=True)
                    predictions.append(pred)
                    uncertainties.append(std)
                elif name == 'rf' and return_uncertainty:
                    pred = model.predict(X)
                    predictions.append(pred)
                    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
                    uncertainties.append(np.std(tree_preds, axis=0))
                elif name == 'ngb' and return_uncertainty:
                    dist = model.pred_dist(X)
                    predictions.append(dist.loc)
                    uncertainties.append(dist.scale)
                else:
                    pred = model.predict(X)
                    predictions.append(pred)
                    if return_uncertainty:
                        uncertainties.append(np.zeros_like(pred))
                        
            except Exception as e:
                logger.warning(f"{name} failed during prediction: {e}")

        if not predictions:
            raise ValueError("No successful predictions from any model")

        # Clamp per-model predictions to the physical training range (± a margin)
        # BEFORE averaging or computing variance. Boosting models (xgb, ngb) can
        # extrapolate to wildly unphysical values on out-of-distribution features
        # (e.g. an adsorption energy of hundreds of eV), which corrupts both the
        # ensemble mean and — catastrophically — the ensemble variance, producing
        # nonsensical uncertainties like ±487 eV. Clamping keeps a single
        # extrapolating model from poisoning the ensemble; rf/cb are already
        # bounded by construction, so this only reins in the runaway extrapolators.
        y_min = getattr(self, "y_train_min", None)
        y_max = getattr(self, "y_train_max", None)
        if y_min is not None and y_max is not None:
            span = y_max - y_min
            lo, hi = y_min - 0.5 * span, y_max + 0.5 * span
            predictions = [np.clip(p, lo, hi) for p in predictions]

        ensemble_pred = np.mean(predictions, axis=0)

        if return_uncertainty:
            model_uncertainty = np.mean(uncertainties, axis=0)
            ensemble_variance = np.var(predictions, axis=0)
            base_uncertainty = np.sqrt(model_uncertainty**2 + ensemble_variance)

            # Apply conformal multiplier (calibrates the *magnitude* so reported
            # intervals achieve their target coverage). getattr() defaults keep
            # this working for models pickled BEFORE these attributes existed
            # (unpickling skips __init__): an old model simply gets no calibration.
            total_uncertainty = base_uncertainty.copy()
            conformal_q = getattr(self, "conformal_q", None)
            if conformal_q is not None:
                total_uncertainty = total_uncertainty * conformal_q

            # Add the OOD distance term. This counteracts the RandomForest
            # tree-spread COLLAPSE far from the training manifold — the exact
            # regime where generated candidates were confidently wrong.
            ood = getattr(self, "ood", None)
            if ood is not None and getattr(ood, "fitted", False):
                try:
                    total_uncertainty = total_uncertainty + ood.inflate(X)
                except Exception as e:
                    logger.debug(f"OOD inflation skipped: {e}")

            # Safety cap: a reported uncertainty far larger than the whole training
            # range is meaningless (the target is physically bounded). Cap it so a
            # pathological model/MAPIE interval can't emit values like ±487 eV.
            # The cap is still very large (a strong "do not trust" signal) but finite.
            if y_min is not None and y_max is not None:
                total_uncertainty = np.minimum(total_uncertainty, 3.0 * (y_max - y_min))

            return ensemble_pred, total_uncertainty

        return ensemble_pred

    def extrapolation_flags(self, X, predictions=None, ood_sigma_threshold=2.0):
        """Flag predictions that should NOT be trusted for candidate selection.

        A candidate is flagged when (a) its predicted value extrapolates beyond
        the training target range, or (b) it sits far outside the training
        feature manifold (OOD distance >> typical). These are the conditions
        under which the DFT validation found 5-11 eV errors. Returns a boolean
        array (True = unreliable / out-of-distribution)."""
        X = np.asarray(X)
        n = X.shape[0]
        flags = np.zeros(n, dtype=bool)
        y_min = getattr(self, "y_train_min", None)
        y_max = getattr(self, "y_train_max", None)
        if predictions is not None and y_min is not None and y_max is not None:
            p = np.asarray(predictions)
            margin = 0.1 * (y_max - y_min)
            flags |= (p < y_min - margin) | (p > y_max + margin)
        ood = getattr(self, "ood", None)
        if ood is not None and getattr(ood, "fitted", False):
            try:
                d = ood.ood_score(X)
                med = ood.train_d_median or np.median(d)
                flags |= d > (1.0 + ood_sigma_threshold) * med
            except Exception:
                pass
        return flags

    def get_model_performance(self):
        """Return model performance summary"""
        return pd.DataFrame(self.training_scores).T.round(4)
    
    def get_performance_string(self):
        """Returns a prettified string representation of the performance table"""
        df = self.get_model_performance()
        
        # Try using tabulate for a professional grid look
        try:
            from tabulate import tabulate
            # 'psql' style is very clean: | col | col |
            return tabulate(df, headers='keys', tablefmt='psql', floatfmt=".4f")
        except ImportError:
            # Fallback: Use pandas to_string with forced column spacing and formatting
            return df.to_string(
                col_space=12,         # Force minimum width for columns
                justify='right',      # Right align numbers
                float_format="{:.4f}".format # Consistent decimals
            )

