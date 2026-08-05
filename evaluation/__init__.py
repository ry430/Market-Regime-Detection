"""Model-selection diagnostics (§6.7) and cross-model agreement metrics (§6.8)."""

from .model_selection import (
    full_model_selection_report,
    hmm_model_selection,
    gmm_model_selection,
    kmeans_model_selection,
)
from .agreement import pairwise_agreement, label_transition_points, changepoint_agreement

__all__ = [
    "full_model_selection_report",
    "hmm_model_selection",
    "gmm_model_selection",
    "kmeans_model_selection",
    "pairwise_agreement",
    "label_transition_points",
    "changepoint_agreement",
]
