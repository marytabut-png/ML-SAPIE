# ml_sapie/src/ml/training.py

import logging
import numpy as np
import pickle
from pathlib import Path # Added for Path type hint
from sklearn.preprocessing import StandardScaler # Explicitly import for type hint
from sklearn.model_selection import train_test_split # Added for calibration
from typing import Dict, Any, List, Optional, Tuple # Added for type hinting
from ..config import MLConfig # Import Pydantic MLConfig model
from .models import StabilityPredictor
from ..plotting.plots import plot_feature_importance # Added import

logger = logging.getLogger(__name__)


def calculate_uncertainty_calibration(predictor, X_test, y_test) -> float:
    """
    Calculate calibration factor for uncertainty estimates.
    
    The calibration factor = mean(|actual_error|) / mean(uncertainty_estimate)

    This factor scales the model's uncertainty to match actual prediction errors.
    A well-calibrated model yields a factor close to 1.0.
    
    Parameters
    ----------
    predictor : StabilityPredictor
        Trained predictor with uncertainty estimates
    X_test : np.ndarray
        Test feature vectors
    y_test : np.ndarray
        Test target values
        
    Returns
    -------
    float
        Calibration factor to multiply uncertainties by
    """
    try:
        # Get predictions and uncertainties
        predictions = []
        uncertainties = []
        
        for model_name, model in predictor.models.items():
            if hasattr(model, 'predict'):
                pred = model.predict(X_test)
                predictions.append(pred)
                
                # Try to get uncertainty
                if hasattr(model, '_final_estimator'):  # Pipeline
                    if hasattr(model._final_estimator, 'sigma_'):
                        uncertainties.append(model._final_estimator.sigma_)
                elif hasattr(model, 'sigma_'):  # GPR
                    _, sig = model.predict(X_test, return_std=True)
                    uncertainties.append(sig)
        
        # Calculate mean absolute errors
        predictions_array = np.array(predictions)
        mean_pred = predictions_array.mean(axis=0)
        errors = np.abs(mean_pred - y_test)
        mean_error = errors.mean()
        
        # Calculate mean uncertainty
        if uncertainties:
            uncertainties_array = np.array(uncertainties)
            mean_uncertainty = uncertainties_array.mean()
        else:
            # Fallback: use prediction std across models
            mean_uncertainty = predictions_array.std(axis=0).mean()
        
        if mean_uncertainty > 0:
            calibration_factor = mean_error / mean_uncertainty
        else:
            calibration_factor = 1.0
        
        logger.info(f"Uncertainty Calibration: mean_error={mean_error:.4f} eV, mean_uncertainty={mean_uncertainty:.4f} eV")
        logger.info(f"Calibration factor: {calibration_factor:.2f}x")
        
        return calibration_factor
        
    except Exception as e:
        logger.warning(f"Could not calculate calibration factor: {e}. Using default 1.0")
        return 1.0


def print_training_summary(predictor_total, predictor_ads, X_scaled, y_total, y_ads, output_dir):
    """Print a comprehensive training summary with model comparison and key metrics."""
    
    try:
        import pandas as pd
        
        # Get performance data for both targets
        perf_total = predictor_total.get_model_performance()
        perf_ads = predictor_ads.get_model_performance()
        
        # Find best models
        best_total_model = perf_total.loc[perf_total['test_r2'].idxmax()]
        best_ads_model = perf_ads.loc[perf_ads['test_r2'].idxmax()]
        
        logger.info("=" * 80)
        logger.info("TRAINING SUMMARY - COMPREHENSIVE PERFORMANCE ANALYSIS")
        logger.info("=" * 80)
        
        # Dataset summary
        logger.info("\n📊 DATASET SUMMARY")
        logger.info(f"  Training samples: {len(X_scaled)}")
        logger.info(f"  Feature dimensions: {X_scaled.shape[1]}")
        logger.info(f"  Total energy range: {y_total.min():.3f} to {y_total.max():.3f} eV")
        logger.info(f"  Adsorption energy range: {y_ads.min():.3f} to {y_ads.max():.3f} eV")
        
        # Best models
        logger.info("\n🏆 BEST PERFORMING MODELS")
        logger.info(f"  Total Energy: {best_total_model.name}")
        logger.info(f"    ├─ Test R²: {best_total_model['test_r2']:.4f}")
        logger.info(f"    ├─ MAE: {best_total_model['test_mae']:.4f} eV")
        logger.info(f"    └─ CV: {best_total_model['cv_mean']:.4f} ± {best_total_model['cv_std']:.4f}")
        
        logger.info(f"\n  Adsorption Energy: {best_ads_model.name}")
        logger.info(f"    ├─ Test R²: {best_ads_model['test_r2']:.4f}")
        logger.info(f"    ├─ MAE: {best_ads_model['test_mae']:.4f} eV")
        logger.info(f"    └─ CV: {best_ads_model['cv_mean']:.4f} ± {best_ads_model['cv_std']:.4f}")
        
        # Key insights
        logger.info("\n📈 KEY INSIGHTS")
        overfitting_gap_total = best_total_model['train_r2'] - best_total_model['test_r2']
        overfitting_gap_ads = best_ads_model['train_r2'] - best_ads_model['test_r2']
        
        if overfitting_gap_total < 0.02:
            logger.info(f"  ✅ Excellent generalization on Total Energy (gap: {overfitting_gap_total:.2%})")
        elif overfitting_gap_total < 0.05:
            logger.info(f"  ⚠️  Good generalization on Total Energy (gap: {overfitting_gap_total:.2%})")
        else:
            logger.info(f"  ⚠️  Monitor Total Energy overfitting (gap: {overfitting_gap_total:.2%})")
        
        if overfitting_gap_ads < 0.10:
            logger.info(f"  ✅ Good generalization on Adsorption Energy (gap: {overfitting_gap_ads:.2%})")
        else:
            logger.info(f"  ⚠️  Adsorption prediction shows higher complexity (gap: {overfitting_gap_ads:.2%})")
        
        # Recommendation
        logger.info("\n💡 RECOMMENDATIONS")
        if best_total_model['test_r2'] > 0.97:
            logger.info("  ✅ Total Energy model: PRODUCTION-READY (excellent accuracy)")
        if best_ads_model['test_r2'] > 0.80:
            logger.info("  ✅ Adsorption Energy model: GOOD (reliable for screening)")
        else:
            logger.info("  ⚠️  Adsorption Energy model: Consider feature engineering or hyperparameter tuning")
        
        logger.info("\n" + "=" * 80)
        
    except Exception as e:
        logger.debug(f"Could not generate training summary: {e}")

def train_ml_models(results: List[Dict[str, Any]], feature_vectors: np.ndarray, feature_names: List[str], ml_config: MLConfig, output_dir: Path) -> Tuple[Any, Any]: # Added feature_names
    """
    Trains machine learning models for both total energy and adsorption energy prediction.
    It prepares the data, trains specified models, evaluates their performance,
    and saves the trained models and performance metrics.

    Parameters
    ----------
    results : List[Dict[str, Any]]
        A list of dictionaries, where each dictionary contains the processed
        data for a VASP system.
    feature_vectors : np.ndarray
        The scaled and PCA-reduced feature vectors for all systems.
    feature_names : List[str]
        List of all feature names corresponding to the feature vectors.
    ml_config : Dict[str, Any]
        A dictionary containing the machine learning configuration, including
        model types, hyperparameters, and performance thresholds.
    output_dir : Path
        The path to the output directory where models and performance data will be saved.

    Returns
    -------
    Tuple[Any, Any]
        A tuple containing the trained `StabilityPredictor` objects for
        (predictor_total, predictor_ads). These can be used for making predictions.
        Raises an exception if training fails.
    """
    logger.info("=" * 60)
    logger.info("STARTING MACHINE LEARNING ANALYSIS")
    logger.info("=" * 60)

    try:
        total_energies = []
        adsorption_energies = []
        valid_systems = []

        # Collect target values and system names
        for i, result in enumerate(results):
            try:
                # Check for non-empty lists for both total and adsorption energies
                if result.get("total_energies") and result.get("adsorption_energies"):
                    total_energy = result["total_energies"][0][0]
                    ads_energy = result["adsorption_energies"][0][0]
                    
                    total_energies.append(total_energy)
                    adsorption_energies.append(ads_energy)
                    valid_systems.append(result["name"])
                else:
                    # This will naturally skip systems that are missing either energy value
                    pass
            except (IndexError, TypeError) as e:
                logger.warning(f"Error unpacking energy for system {result.get('name', 'unknown')}: {e}. Skipping.")
                pass

        # We will need to create a mask for feature_vectors to align with valid_systems
        valid_indices = [i for i, result in enumerate(results) if result.get("total_energies") and result.get("adsorption_energies")]
        X_scaled = feature_vectors[valid_indices]


        if len(valid_systems) < 10:
            logger.error(f"Insufficient training data: only {len(valid_systems)} valid systems")
            return None, None

        # Convert to numpy arrays
        y_total = np.array(total_energies)
        y_ads = np.array(adsorption_energies)

        logger.info(f"Prepared {len(valid_systems)} valid training samples with {X_scaled.shape[1]} features")
        logger.info(f"Feature matrix shape: {X_scaled.shape}")
        logger.info(f"Total energy range: {y_total.min():.3f} to {y_total.max():.3f} eV")
        logger.info(f"Adsorption energy range: {y_ads.min():.3f} to {y_ads.max():.3f} eV")

        # Train models
        logger.info("Training models for total energy prediction...")
        predictor_total = StabilityPredictor(ml_config.dict()) # Convert to dict as StabilityPredictor expects dict
        predictor_total.train_models(X_scaled, y_total, output_dir=output_dir, target_name="Total Energy")

        logger.info("Training models for adsorption energy prediction...")
        predictor_ads = StabilityPredictor(ml_config.dict()) # Convert to dict
        predictor_ads.train_models(X_scaled, y_ads, output_dir=output_dir, target_name="Adsorption Energy")

        # Save models
        model_data = {
            "predictor_total": predictor_total,
            "predictor_ads": predictor_ads,
            "ml_config": ml_config.dict(), # Convert to dict before saving
        }
        model_path = output_dir / "models" / "trained_ml_models.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(model_path), "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"ML models saved to {model_path}")

        # --- Generate Feature Importance Plots ---
        # We plot feature importance for the adsorption energy predictor
        plot_feature_importance(predictor_ads.feature_importance, feature_names, output_dir)

        logger.info("=" * 60)
        logger.info("STARTING ENERGY PREDICTIONS PERFORMANCE")
        logger.info("=" * 60)

        # --- Print Total Energy Performance ---
        logger.info("Total Energy Prediction Performance:")
        logger.info("\n" + predictor_total.get_performance_string())

        # --- Print Adsorption Energy Performance ---
        logger.info("Adsorption Energy Prediction Performance:")
        logger.info("\n" + predictor_ads.get_performance_string())

        # Print comprehensive training summary
        print_training_summary(predictor_total, predictor_ads, X_scaled, y_total, y_ads, output_dir)

        # Calculate uncertainty calibration factors
        logger.info("\n" + "=" * 60)
        logger.info("UNCERTAINTY CALIBRATION")
        logger.info("=" * 60)
        
        test_size = ml_config.test_size if hasattr(ml_config, 'test_size') else 0.2
        random_state = ml_config.random_state if hasattr(ml_config, 'random_state') else 42

        X_train, X_test, _, y_test_total = train_test_split(
            X_scaled, y_total, test_size=test_size, random_state=random_state
        )
        _, _, _, y_test_ads = train_test_split(
            X_scaled, y_ads, test_size=test_size, random_state=random_state
        )

        calib_total = calculate_uncertainty_calibration(predictor_total, X_test, y_test_total)
        calib_ads = calculate_uncertainty_calibration(predictor_ads, X_test, y_test_ads)
        
        # Store calibration factors
        calibration_data = {
            'calibration_factor_total': float(calib_total),
            'calibration_factor_ads': float(calib_ads),
        }
        
        calib_path = output_dir / "uncertainty_calibration.pkl"
        with open(str(calib_path), "wb") as f:
            pickle.dump(calibration_data, f)
        logger.info(f"Calibration factors saved to {calib_path}")

        # Save to CSV
        perf_total_path = output_dir / "total_energy_performance.csv"
        predictor_total.get_model_performance().to_csv(str(perf_total_path))

        perf_ads_path = output_dir / "adsorption_energy_performance.csv"
        predictor_ads.get_model_performance().to_csv(str(perf_ads_path))

        return predictor_total, predictor_ads

    except Exception as e:
        logger.error(f"Error in ML training: {e}")
        raise
