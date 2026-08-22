"""
tests/test_evaluation.py

Direct tests for evaluation/agreement.py and evaluation/model_selection.py
-- added during a coverage-driven refinement pass (measured, not assumed:
both modules sat at 0% coverage; the "done when" criterion for spec §12
Phase 6 was originally satisfied only via examples/run_regime_detection_demo.py's
end-to-end output, not an automated regression check). Not one of the
spec's originally-listed 6 test files (§4/§10) -- a deliberate, documented
addition once actual coverage data made the gap visible, not scope creep
for its own sake.
"""

import numpy as np
import pandas as pd
import pytest

from evaluation.agreement import changepoint_agreement, label_transition_points, pairwise_agreement
from evaluation.model_selection import (
    full_model_selection_report,
    gmm_model_selection,
    hmm_model_selection,
    kmeans_model_selection,
)

# ------------------------------------------------------------ agreement ---


def test_pairwise_agreement_identical_sequences_score_one():
    seqs = {"a": np.array([0, 0, 1, 1, 2, 2]), "b": np.array([0, 0, 1, 1, 2, 2])}
    df = pairwise_agreement(seqs)

    assert len(df) == 1  # one pair from 2 models
    row = df.iloc[0]
    assert row["adjusted_rand_score"] == pytest.approx(1.0)
    assert row["normalized_mutual_info"] == pytest.approx(1.0)


def test_pairwise_agreement_is_label_numbering_invariant():
    """Spec §6.2/§6.8: raw state indices are arbitrary -- relabeling every
    '0' as '5' and every '1' as '9' must not change the agreement score."""
    a = np.array([0, 0, 1, 1, 0, 1])
    b = np.array([5, 5, 9, 9, 5, 9])  # same partition, different numbering
    df = pairwise_agreement({"a": a, "b": b})
    assert df.iloc[0]["adjusted_rand_score"] == pytest.approx(1.0)


def test_pairwise_agreement_three_models_gives_three_pairs():
    seqs = {
        "hmm": np.array([0, 0, 1, 1]),
        "gmm": np.array([0, 1, 1, 1]),
        "kmeans": np.array([1, 1, 0, 0]),
    }
    df = pairwise_agreement(seqs)
    assert len(df) == 3  # C(3,2)
    assert set(df.columns) == {"model_a", "model_b", "adjusted_rand_score", "normalized_mutual_info"}


def test_pairwise_agreement_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        pairwise_agreement({"a": np.zeros(10), "b": np.zeros(9)})


def test_label_transition_points_known_sequence():
    labels = np.array(["a", "a", "b", "b", "b", "a"])
    # transitions: index 2 (a->b) and index 5 (b->a)
    np.testing.assert_array_equal(label_transition_points(labels), [2, 5])


def test_label_transition_points_no_change_is_empty():
    labels = np.array(["a", "a", "a", "a"])
    assert len(label_transition_points(labels)) == 0


def test_label_transition_points_short_input_is_empty():
    assert len(label_transition_points(np.array(["a"]))) == 0
    assert len(label_transition_points(np.array([]))) == 0


def test_changepoint_agreement_known_overlap():
    bocpd_cps = np.array([10, 50, 90])
    transitions = {
        "close": np.array([12, 48]),  # both within tolerance=5 of a bocpd cp
        "far": np.array([200]),  # nowhere near any bocpd cp
    }
    df = changepoint_agreement(bocpd_cps, transitions, tolerance=5)

    close_row = df[df["model"] == "close"].iloc[0]
    assert close_row["frac_model_near_bocpd"] == pytest.approx(1.0)  # both of its transitions matched

    far_row = df[df["model"] == "far"].iloc[0]
    assert far_row["frac_model_near_bocpd"] == pytest.approx(0.0)


def test_changepoint_agreement_handles_empty_inputs_without_crashing():
    df = changepoint_agreement(np.array([]), {"m": np.array([1, 2, 3])}, tolerance=5)
    assert np.isnan(df.iloc[0]["frac_model_near_bocpd"])

    df2 = changepoint_agreement(np.array([1, 2, 3]), {"m": np.array([])}, tolerance=5)
    assert np.isnan(df2.iloc[0]["frac_model_near_bocpd"])


# ------------------------------------------------------------------- model_selection ---


def _two_blob_X(n=200, seed=0):
    rng = np.random.RandomState(seed)
    n0 = n // 2
    X0 = rng.multivariate_normal([0, 0], np.eye(2) * 0.5, size=n0)
    X1 = rng.multivariate_normal([4, 4], np.eye(2) * 0.5, size=n - n0)
    return np.vstack([X0, X1])


def test_hmm_model_selection_shape_and_finiteness():
    X = _two_blob_X()
    df = hmm_model_selection(X, candidate_n_regimes=[2, 3], random_state=0, n_restarts=2)
    assert list(df.index) == [2, 3]
    assert {"log_likelihood", "bic"} <= set(df.columns)
    assert np.isfinite(df["bic"]).all()


def test_gmm_model_selection_shape_and_finiteness():
    X = _two_blob_X()
    df = gmm_model_selection(X, candidate_n_regimes=[2, 3], random_state=0)
    assert list(df.index) == [2, 3]
    assert {"bic", "aic"} <= set(df.columns)
    assert np.isfinite(df[["bic", "aic"]].values).all()


def test_kmeans_model_selection_silhouette_nan_at_k1():
    X = _two_blob_X()
    df = kmeans_model_selection(X, candidate_n_regimes=[1, 2, 3], random_state=0)
    assert list(df.index) == [1, 2, 3]
    assert np.isnan(df.loc[1, "silhouette"])  # undefined for a single cluster -- must not crash
    assert not np.isnan(df.loc[2, "silhouette"])
    # Inertia must be monotonically non-increasing as k grows (more clusters
    # can only ever fit the data at least as well).
    assert df.loc[1, "inertia"] >= df.loc[2, "inertia"] >= df.loc[3, "inertia"]


def test_full_model_selection_report_has_all_three_models():
    X = _two_blob_X(n=100)
    report = full_model_selection_report(X, candidate_n_regimes=[2, 3], random_state=0)
    assert set(report.keys()) == {"hmm", "gmm", "kmeans"}
    for df in report.values():
        assert isinstance(df, pd.DataFrame)
        assert list(df.index) == [2, 3]
