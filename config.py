"""
config.py

Global configuration defaults for the market regime detection system
(spec §7 "Configuration Reference"). Every value here is a DEFAULT ONLY --
every model / function that uses one accepts it as an explicit, overridable
argument. Nothing in this codebase reads from this module implicitly at
call time; modules import `DEFAULT_CONFIG` and use its fields as ordinary
function-default values, so a caller can always override per-call without
touching this file.

Non-functional requirement from spec §9: log `random_state` with every run
so fits are reproducible. `DEFAULT_CONFIG.seed` is `None` by default
(numpy/sklearn/hmmlearn all treat `random_state=None` as "use fresh
entropy") -- set it explicitly for a reproducible run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RegimeDetectionConfig:
    # --- models ---
    n_regimes: int = 4  # Target regime count; validate against evaluation/model_selection.py (spec §6.7)

    # --- features ---
    window_vol: int = 20  # Bars in the rolling volatility window (trailing, right-aligned only -- spec §11)

    # --- HMM (spec §6.2) ---
    hmm_n_iter: int = 1000  # Max EM iterations
    hmm_n_restarts: int = 10  # Random restarts to avoid local optima (hmmlearn has no built-in n_init)
    hmm_covariance_type: str = "full"  # Emission covariance structure

    # --- GMM (spec §6.3) ---
    gmm_n_init: int = 10  # sklearn-native restart count
    gmm_covariance_type: str = "full"

    # --- K-Means (spec §6.4) ---
    kmeans_n_init: int = 10  # sklearn-native restart count; set explicitly, sklearn's default has changed across versions

    # --- Bayesian Change Point Detection (spec §6.5) ---
    bocpd_hazard_rate: float = 1 / 250  # Constant hazard -> ~250-bar expected segment length

    # --- Labeling (spec §6.6) ---
    high_vol_percentile: float = 75  # Volatility percentile threshold for the high-volatility label

    # --- Reproducibility ---
    seed: Optional[int] = None  # Reproducibility seed; set explicitly and log it with every run (spec §9)


DEFAULT_CONFIG = RegimeDetectionConfig()
