"""Regime labeling: maps arbitrary model states/clusters onto bull/bear/high_volatility/sideways (spec §6.6)."""

from .regime_labeler import label_regimes, build_state_to_label_map, REGIME_LABELS, BULL, BEAR, HIGH_VOL, SIDEWAYS

__all__ = [
    "label_regimes",
    "build_state_to_label_map",
    "REGIME_LABELS",
    "BULL",
    "BEAR",
    "HIGH_VOL",
    "SIDEWAYS",
]
