"""Regime labeling: maps arbitrary model states/clusters onto bull/bear/high_volatility/sideways (spec §6.6)."""

from .regime_labeler import (
    BEAR,
    BULL,
    HIGH_VOL,
    REGIME_LABELS,
    SIDEWAYS,
    build_state_to_label_map,
    label_regimes,
)

__all__ = [
    "BEAR",
    "BULL",
    "HIGH_VOL",
    "REGIME_LABELS",
    "SIDEWAYS",
    "build_state_to_label_map",
    "label_regimes",
]
