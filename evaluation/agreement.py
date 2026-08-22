"""
evaluation/agreement.py

Cross-model agreement diagnostics (spec §6.8):
  - Pairwise label-sequence agreement between HMM / GMM / K-Means via
    adjusted_rand_score and normalized_mutual_info_score -- both are
    invariant to arbitrary label numbering, which matters given §6.2's
    "state indices are arbitrary" point (these metrics work equally well
    on raw state indices or on the labeler's named regimes).
  - BOCPD changepoints vs. the transition points implied by each
    classification model's label sequence, as an independent sanity check:
    do unrelated methods roughly agree on WHEN something shifted, even if
    they disagree on labeling nuances?
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def pairwise_agreement(label_sequences: dict[str, np.ndarray]) -> pd.DataFrame:
    """
    label_sequences: {"hmm": array_of_labels, "gmm": ..., "kmeans": ...}
    (raw state indices OR string regime labels both work -- both metrics
    are label-numbering invariant).

    Returns a long-format DataFrame: one row per model pair, with ARI and NMI.
    """
    names = list(label_sequences.keys())
    lengths = {name: len(seq) for name, seq in label_sequences.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"label_sequences must be equal length across models, got {lengths}")

    rows = []
    for a, b in combinations(names, 2):
        seq_a, seq_b = label_sequences[a], label_sequences[b]
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "adjusted_rand_score": adjusted_rand_score(seq_a, seq_b),
                "normalized_mutual_info": normalized_mutual_info_score(seq_a, seq_b),
            }
        )
    return pd.DataFrame(rows)


def label_transition_points(labels: Sequence) -> np.ndarray:
    """
    Integer time indices where the label sequence changes value from the
    previous step -- the classification-side counterpart to BOCPD's
    explicit changepoints (spec §6.8).
    """
    labels_arr = np.asarray(labels)
    if len(labels_arr) < 2:
        return np.array([], dtype=int)
    changed = labels_arr[1:] != labels_arr[:-1]
    return np.where(changed)[0] + 1  # +1: index of the NEW segment's first point


def changepoint_agreement(
    bocpd_changepoints: np.ndarray, model_transition_points: dict[str, np.ndarray], tolerance: int = 5
) -> pd.DataFrame:
    """
    For each classification model, what fraction of its label-transition
    points fall within `tolerance` steps of a BOCPD-flagged changepoint
    (and vice versa)? A sanity check, not a formal metric -- BOCPD and the
    classification models answer related but different questions (spec §3),
    so exact alignment isn't expected, only rough agreement on timing.
    """
    bocpd_changepoints = np.asarray(bocpd_changepoints)
    rows = []
    for name, transitions in model_transition_points.items():
        transitions = np.asarray(transitions)

        if len(transitions) == 0 or len(bocpd_changepoints) == 0:
            rows.append(
                {
                    "model": name,
                    "n_model_transitions": len(transitions),
                    "n_bocpd_changepoints": len(bocpd_changepoints),
                    "frac_model_near_bocpd": np.nan,
                    "frac_bocpd_near_model": np.nan,
                }
            )
            continue

        model_near_bocpd = np.array([np.any(np.abs(bocpd_changepoints - t) <= tolerance) for t in transitions])
        bocpd_near_model = np.array([np.any(np.abs(transitions - c) <= tolerance) for c in bocpd_changepoints])

        rows.append(
            {
                "model": name,
                "n_model_transitions": len(transitions),
                "n_bocpd_changepoints": len(bocpd_changepoints),
                "frac_model_near_bocpd": model_near_bocpd.mean(),
                "frac_bocpd_near_model": bocpd_near_model.mean(),
            }
        )
    return pd.DataFrame(rows)
