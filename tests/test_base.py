"""
tests/test_base.py

Direct tests for models/base.py's RegimeResult validation -- added during a
coverage-driven refinement pass (measured, not assumed: __post_init__'s two
ValueError branches were never triggered by any other test, since every
existing test exercises label_regimes() with already-consistent inputs).
Not one of the spec's originally-listed 6 test files (§4/§10) -- a
deliberate, documented addition once actual coverage data made the gap
visible, not scope creep for its own sake.

The abstract RegimeModel methods themselves (fit/predict/predict_proba/
probabilities_are_calibrated) are intentionally not tested here: Python's
ABC machinery makes them uninstantiable/uncallable directly, so there is no
meaningful behavior to assert beyond "the concrete subclasses override
them" -- already covered by test_hmm_model.py / test_gmm_model.py /
test_kmeans_model.py actually calling those methods.
"""

import numpy as np
import pandas as pd
import pytest

from models.base import RegimeResult


def _valid_kwargs(n=5, n_regimes=2):
    return {
        "timestamps": pd.date_range("2024-01-01", periods=n),
        "raw_states": np.zeros(n, dtype=int),
        "labels": np.array(["bull"] * n),
        "probabilities": np.full((n, n_regimes), 1.0 / n_regimes),
        "state_to_label": {0: "bull", 1: "bear"},
        "model_name": "test",
        "n_regimes": n_regimes,
    }


def test_valid_construction_succeeds():
    result = RegimeResult(**_valid_kwargs())
    assert result.n_regimes == 2
    assert result.probabilities_are_calibrated is True  # documented default


def test_rejects_mismatched_raw_states_length():
    kwargs = _valid_kwargs(n=5)
    kwargs["raw_states"] = np.zeros(4, dtype=int)  # one short
    with pytest.raises(ValueError, match="misaligned"):
        RegimeResult(**kwargs)


def test_rejects_mismatched_labels_length():
    kwargs = _valid_kwargs(n=5)
    kwargs["labels"] = np.array(["bull"] * 3)
    with pytest.raises(ValueError, match="misaligned"):
        RegimeResult(**kwargs)


def test_rejects_mismatched_probabilities_row_count():
    kwargs = _valid_kwargs(n=5, n_regimes=2)
    kwargs["probabilities"] = np.full((3, 2), 0.5)  # too few rows
    with pytest.raises(ValueError, match="misaligned"):
        RegimeResult(**kwargs)


def test_rejects_probabilities_column_count_not_matching_n_regimes():
    kwargs = _valid_kwargs(n=5, n_regimes=4)
    kwargs["probabilities"] = np.full((5, 2), 0.5)  # 2 columns, but n_regimes=4
    with pytest.raises(ValueError, match="expected n_regimes=4"):
        RegimeResult(**kwargs)


def test_probabilities_are_calibrated_can_be_set_false():
    kwargs = _valid_kwargs()
    kwargs["probabilities_are_calibrated"] = False
    result = RegimeResult(**kwargs)
    assert result.probabilities_are_calibrated is False
