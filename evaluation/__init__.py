"""Model-selection diagnostics (§6.7) and cross-model agreement metrics (§6.8)."""

from .agreement import (
    changepoint_agreement,
    label_transition_points,
    pairwise_agreement,
)
from .model_selection import (
    full_model_selection_report,
    gmm_model_selection,
    hmm_model_selection,
    kmeans_model_selection,
)

__all__ = [
    "changepoint_agreement",
    "full_model_selection_report",
    "gmm_model_selection",
    "hmm_model_selection",
    "kmeans_model_selection",
    "label_transition_points",
    "pairwise_agreement",
]
