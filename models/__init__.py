"""
Regime classification models (HMM, GMM, K-Means) sharing the RegimeModel
interface (base.py), plus Bayesian Change Point Detection -- a related but
structurally different technique that does NOT implement RegimeModel
(see bayesian_changepoint.py's module docstring).
"""

from .base import RegimeModel, RegimeResult
from .hmm_model import HMMRegimeModel
from .gmm_model import GMMRegimeModel
from .kmeans_model import KMeansRegimeModel
from .bayesian_changepoint import BOCPD, NormalGammaParams

__all__ = [
    "RegimeModel",
    "RegimeResult",
    "HMMRegimeModel",
    "GMMRegimeModel",
    "KMeansRegimeModel",
    "BOCPD",
    "NormalGammaParams",
]
