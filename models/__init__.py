"""
Regime classification models (HMM, GMM, K-Means) sharing the RegimeModel
interface (base.py), plus Bayesian Change Point Detection -- a related but
structurally different technique that does NOT implement RegimeModel
(see bayesian_changepoint.py's module docstring).
"""

from .base import RegimeModel, RegimeResult
from .bayesian_changepoint import BOCPD, NormalGammaParams
from .gmm_model import GMMRegimeModel
from .hmm_model import HMMRegimeModel
from .kmeans_model import KMeansRegimeModel

__all__ = [
    "BOCPD",
    "GMMRegimeModel",
    "HMMRegimeModel",
    "KMeansRegimeModel",
    "NormalGammaParams",
    "RegimeModel",
    "RegimeResult",
]
