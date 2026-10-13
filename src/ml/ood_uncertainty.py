# src/ml/ood_uncertainty.py
"""
Out-of-distribution (OOD) aware uncertainty for the stability predictor.

WHY THIS EXISTS
---------------
The generator proposes candidate geometries (UFF-relaxed S-on-surface placements)
that are frequently far from the DFT-relaxed training manifold. On a DFT
validation of 10 generated candidates the predictor was *confidently wrong*:
  - predicted E_ads < 0 (adsorbed) for all 10, but DFT found 6 unbound (E_ads up
    to +7.8 eV);
  - mean |error| = 5.8 eV while the quoted uncertainty was ~0.28 eV;
  - 0 % of errors were covered by 2x the uncertainty.

The failures are exactly the candidates whose S does not anchor to Au after DFT
relaxation — i.e. geometries the UFF pre-relaxation could not place correctly.
A RandomForest cannot extrapolate beyond its training range, and its tree-spread
(the current uncertainty signal) does not grow for such extrapolation. A
distance-to-training-manifold signal does, and is a standard, model-agnostic OOD
detector.

WHAT THIS DOES
--------------
At fit time it builds a cheap representation of the training feature manifold
(StandardScaler -> randomized PCA -> k-NN index) and calibrates, on a holdout, a
*linear* map from mean k-NN distance to absolute prediction error. At predict
time it returns an additive uncertainty term  sigma_ood = a + b * d_knn  that
inflates the reported uncertainty for candidates lying far from anything seen in
training. The base (in-distribution) uncertainty is unchanged, so nothing
regresses for normal predictions.

It is intentionally self-contained and optional: StabilityPredictor calls
`fit(...)` after training and `inflate(...)` inside predict_ensemble, both guarded
so the rest of the pipeline is unaffected if this module is absent or unfitted.
"""

import logging
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)


class OODUncertainty:
    """Distance-to-training-manifold uncertainty add-on."""

    def __init__(self, n_components: int = 40, k: int = 5, random_state: int = 42):
        self.n_components = n_components
        self.k = k
        self.random_state = random_state
        self.scaler = None
        self.pca = None
        self.nn = None
        self.a = 0.0          # intercept of error ~ a + b * d_knn
        self.b = 0.0          # slope (eV per unit PCA-space distance)
        self.train_d_median = None
        self.fitted = False

    # ------------------------------------------------------------------
    def _embed(self, X):
        Z = self.scaler.transform(X)
        return self.pca.transform(Z)

    def _knn_distance(self, X, exclude_self=False):
        """Mean distance to the k nearest training points."""
        kk = self.k + 1 if exclude_self else self.k
        d, _ = self.nn.kneighbors(self._embed(X), n_neighbors=kk)
        if exclude_self:
            d = d[:, 1:]          # drop the point itself
        return d.mean(axis=1)

    # ------------------------------------------------------------------
    def fit(self, X_train, abs_err_train):
        """Build the manifold index and calibrate distance -> error.

        Parameters
        ----------
        X_train : (n, d) training feature matrix (same space the model sees).
        abs_err_train : (n,) absolute holdout/OOB errors of the trained model on
            those rows, used to calibrate the distance->error slope. If errors
            are unavailable, pass None and a robust default slope is used.
        """
        X_train = np.asarray(X_train, dtype=np.float32)
        n = X_train.shape[0]
        if n < 20:
            logger.warning("OODUncertainty: too few training points (%d); disabled.", n)
            return self

        ncomp = int(min(self.n_components, X_train.shape[1], n - 1))
        self.scaler = StandardScaler().fit(X_train)
        self.pca = PCA(n_components=ncomp, svd_solver="randomized",
                       random_state=self.random_state).fit(self.scaler.transform(X_train))
        Z = self.pca.transform(self.scaler.transform(X_train))
        self.nn = NearestNeighbors(n_neighbors=self.k + 1).fit(Z)

        d_train = self._knn_distance(X_train, exclude_self=True)
        self.train_d_median = float(np.median(d_train))

        if abs_err_train is not None and len(abs_err_train) == n:
            ae = np.asarray(abs_err_train, dtype=float)
            # robust slope via least squares of |error| on d_knn
            A = np.vstack([np.ones_like(d_train), d_train]).T
            coef, *_ = np.linalg.lstsq(A, ae, rcond=None)
            self.a, self.b = float(coef[0]), float(max(coef[1], 0.0))
            logger.info("OODUncertainty calibrated: sigma_ood = %.3f + %.3f * d_knn "
                        "(train d median %.3f)", self.a, self.b, self.train_d_median)
        else:
            # Fallback: scale so that a candidate at 3x the median training
            # distance gets ~1 eV of extra uncertainty.
            self.a, self.b = 0.0, 1.0 / (3.0 * max(self.train_d_median, 1e-6))
            logger.info("OODUncertainty: no errors supplied, using default slope %.3f", self.b)

        self.fitted = True
        return self

    # ------------------------------------------------------------------
    def inflate(self, X):
        """Return the additive OOD uncertainty term (eV) for each row of X.

        Purely the *excess-distance* term  b * max(d_knn - train_median, 0):
        ~0 for in-distribution points (so nothing regresses there) and growing
        linearly as a point leaves the training manifold. The calibration
        intercept ``a`` (baseline in-distribution error) is intentionally NOT
        added — that part is already represented by the base model uncertainty.
        """
        if not self.fitted:
            return np.zeros(len(X), dtype=float)
        d = self._knn_distance(np.asarray(X, dtype=np.float32))
        excess = np.clip(d - self.train_d_median, 0.0, None)
        return self.b * excess

    def ood_score(self, X):
        """Raw mean k-NN distance (for logging / ranking novelty)."""
        if not self.fitted:
            return np.zeros(len(X), dtype=float)
        return self._knn_distance(np.asarray(X, dtype=np.float32))
