"""
models/kmeans_model.py

K-Means regime model (scikit-learn). See spec §6.4.

K-Means gives hard cluster assignments only -- no native probability
output. `predict_proba()` here derives a HEURISTIC soft assignment via
softmax over negative distance-to-centroid, so the dashboard can render
something more granular than a hard label. This is explicitly NOT a
calibrated probability the way GMM's or HMM's outputs are (spec §3, §6.4):
`probabilities_are_calibrated` is False, and callers (labeler, dashboard)
are expected to check that flag and present it accordingly.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans

from config import DEFAULT_CONFIG
from models.base import RegimeModel


class KMeansRegimeModel(RegimeModel):
    def __init__(
        self,
        n_regimes: int = DEFAULT_CONFIG.n_regimes,
        n_init: int = DEFAULT_CONFIG.kmeans_n_init,
        random_state: Optional[int] = DEFAULT_CONFIG.seed,
        softmax_temperature: float = 1.0,
    ):
        self.n_regimes = n_regimes
        self.n_init = n_init
        self.random_state = random_state
        # Purely a DISPLAY parameter controlling how "peaked" the derived
        # heuristic probabilities are -- it never changes predict()'s hard
        # labels. Smaller -> closer to one-hot; larger -> flatter.
        self.softmax_temperature = softmax_temperature
        self.model_: Optional[KMeans] = None

    @property
    def probabilities_are_calibrated(self) -> bool:
        return False  # heuristic softmax-over-distance, not a real posterior

    def fit(self, X: np.ndarray) -> "KMeansRegimeModel":
        # n_init is set EXPLICITLY (not left to the library default) because
        # sklearn's default n_init behavior has changed across versions --
        # spec §6.4.
        self.model_ = KMeans(
            n_clusters=self.n_regimes,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.model_.fit(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Heuristic soft assignment: softmax(-distance_to_centroid / temperature).
        NOT a calibrated probability -- see class docstring and spec §6.4."""
        self._check_fitted()
        distances = self.model_.transform(X)  # (n_samples, n_regimes), distance to each centroid
        return softmax(-distances / self.softmax_temperature, axis=1)

    def inertia(self) -> float:
        self._check_fitted()
        return self.model_.inertia_

    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("KMeansRegimeModel.fit(X) must be called before predict/predict_proba/inertia.")
