"""
labeling/regime_labeler.py

Maps arbitrary raw state/cluster indices (from HMM, GMM, or K-Means) onto
the four named regimes: bull, bear, high_volatility, sideways.

This is the ONE place that interpretation happens. State/cluster indices
are otherwise meaningless and can permute between refits (spec §6.2, §11)
-- every one of the three classification models funnels through this same
function so "bull" means the same thing across all three outputs in the
dashboard (spec §6.6).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG
from models.base import RegimeModel, RegimeResult

BULL = "bull"
BEAR = "bear"
HIGH_VOL = "high_volatility"
SIDEWAYS = "sideways"
REGIME_LABELS = (BULL, BEAR, HIGH_VOL, SIDEWAYS)


def _state_summary(raw_states: np.ndarray, mean_return: np.ndarray, mean_vol: np.ndarray) -> pd.DataFrame:
    """
    Per state/cluster: mean return and mean volatility of the data assigned
    to it, computed directly from UNSTANDARDIZED feature values -- the
    labeling rule is defined over interpretable units, not the standardized
    space the models were fit on.
    """
    unique_states = np.unique(raw_states)
    rows = []
    for s in unique_states:
        mask = raw_states == s
        rows.append(
            {
                "state": s,
                "mean_return": mean_return[mask].mean(),
                "mean_vol": mean_vol[mask].mean(),
                "n_obs": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("state")


def build_state_to_label_map(
    raw_states: np.ndarray,
    returns: np.ndarray,
    volatility: np.ndarray,
    high_vol_percentile: float = DEFAULT_CONFIG.high_vol_percentile,
) -> Dict[int, str]:
    """
    Implements the classification rule from spec §6.6, applied to one
    model's fitted output at a time:

      1. Volatility above the `high_vol_percentile` of ALL observations
         (not a ranking relative to just this model's states) -> high_volatility,
         regardless of return sign. Checked first since elevated volatility
         can coexist with either a positive or negative mean return.
      2. Among the remaining states: the one with the highest mean return -> bull.
      3. The one with the lowest (most negative) mean return -> bear.
      4. Whatever's left -> sideways (near-zero return, low/moderate vol).

    Degrades gracefully with fewer states than labels (e.g. n_regimes < 4):
    later steps simply have nothing left to assign.
    """
    summary = _state_summary(raw_states, returns, volatility)
    vol_threshold = np.percentile(volatility, high_vol_percentile)

    state_to_label: Dict[int, str] = {}
    remaining = summary.copy()

    # Step 1: high-volatility states, by the GLOBAL volatility percentile --
    # a model fit with n_regimes=2 shouldn't be forced to call one of its
    # two states "high_volatility" if neither actually clears the threshold.
    high_vol_mask = remaining["mean_vol"] > vol_threshold
    for state in remaining.index[high_vol_mask]:
        state_to_label[state] = HIGH_VOL
    remaining = remaining.loc[~high_vol_mask]

    if len(remaining) > 0:
        bull_state = remaining["mean_return"].idxmax()
        state_to_label[bull_state] = BULL
        remaining = remaining.drop(index=bull_state)

    if len(remaining) > 0:
        bear_state = remaining["mean_return"].idxmin()
        state_to_label[bear_state] = BEAR
        remaining = remaining.drop(index=bear_state)

    for state in remaining.index:
        state_to_label[state] = SIDEWAYS

    return state_to_label


def label_regimes(
    model: RegimeModel,
    X: np.ndarray,
    timestamps: pd.DatetimeIndex,
    returns: np.ndarray,
    volatility: np.ndarray,
    high_vol_percentile: float = DEFAULT_CONFIG.high_vol_percentile,
    model_name: str = "",
) -> RegimeResult:
    """
    Fit-independent labeling step: takes an ALREADY-FITTED model, runs
    predict()/predict_proba() on X, computes the state->label map from the
    resulting assignment (spec §6.6), and returns a RegimeResult with
    human-readable labels aligned to `timestamps`.

    `returns` and `volatility` must be the UNSTANDARDIZED per-timestep
    values aligned 1:1 with the rows of X (e.g. feature_frame["log_return"]
    and feature_frame["volatility"] from data/features.py) -- the labeling
    rule is defined in real return/volatility units, not standardized ones.
    """
    n = X.shape[0]
    if not (len(timestamps) == n == len(returns) == len(volatility)):
        raise ValueError(
            "label_regimes: X, timestamps, returns, and volatility must all "
            f"have the same length. Got X={n}, timestamps={len(timestamps)}, "
            f"returns={len(returns)}, volatility={len(volatility)}."
        )

    raw_states = model.predict(X)
    probabilities = model.predict_proba(X)

    state_to_label = build_state_to_label_map(
        raw_states, np.asarray(returns), np.asarray(volatility), high_vol_percentile
    )

    labels = np.array([state_to_label[s] for s in raw_states])

    return RegimeResult(
        timestamps=timestamps,
        raw_states=raw_states,
        labels=labels,
        probabilities=probabilities,
        state_to_label=state_to_label,
        model_name=model_name,
        n_regimes=model.n_regimes,
        probabilities_are_calibrated=model.probabilities_are_calibrated,
    )
