"""
models/base.py

Shared interface implemented by every classification-style regime model
(HMM, GMM, K-Means) so the labeler, evaluation code, and dashboard can
treat all three uniformly (spec §5).

Note: Bayesian Change Point Detection (models/bayesian_changepoint.py)
deliberately does NOT implement this interface -- it answers a different
question ("when did things change?" vs. "what regime is this?") and has
its own output shape (spec §3, §6.5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


class RegimeModel(ABC):
    """Common interface for HMM / GMM / K-Means regime classifiers."""

    n_regimes: int
    random_state: Optional[int]

    @abstractmethod
    def fit(self, X: np.ndarray) -> "RegimeModel":
        """Fit the model on a standardized feature matrix (n_samples, n_features)."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Hard regime label (raw, ARBITRARY state/cluster index) per time step, shape (n_samples,).

        Raw indices carry no inherent "bull"/"bear" meaning and can permute
        between refits (spec §6.2, §11) -- route through
        labeling/regime_labeler.py before treating this as a named regime.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Regime probability per time step, shape (n_samples, n_regimes). Rows sum to 1.

        For K-Means this is a derived heuristic (softmax over negative
        distance-to-centroid), NOT a calibrated probability the way GMM's
        (.predict_proba) or HMM's (forward-backward posterior) are --
        see `probabilities_are_calibrated` and spec §3 / §6.4.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def probabilities_are_calibrated(self) -> bool:
        """False for K-Means (heuristic), True for HMM / GMM (genuine posteriors)."""
        raise NotImplementedError


@dataclass
class RegimeResult:
    """Output of running one fitted classification model through the shared labeler."""

    timestamps: pd.DatetimeIndex
    raw_states: np.ndarray  # arbitrary state/cluster index per step, shape (n_samples,)
    labels: np.ndarray  # human-readable regime label per step ("bull"/"bear"/"high_volatility"/"sideways")
    probabilities: np.ndarray  # (n_samples, n_regimes); column j = P(raw state j) at each step
    state_to_label: Dict[int, str]  # mapping used to produce `labels` from `raw_states` (spec §6.6)
    model_name: str
    n_regimes: int
    probabilities_are_calibrated: bool = True

    def __post_init__(self):
        n = len(self.timestamps)
        if not (len(self.raw_states) == len(self.labels) == self.probabilities.shape[0] == n):
            raise ValueError(
                "RegimeResult fields misaligned: "
                f"timestamps={n}, raw_states={len(self.raw_states)}, "
                f"labels={len(self.labels)}, probabilities rows={self.probabilities.shape[0]}"
            )
        if self.probabilities.shape[1] != self.n_regimes:
            raise ValueError(
                f"probabilities has {self.probabilities.shape[1]} columns, "
                f"expected n_regimes={self.n_regimes}"
            )
