"""
tests/test_bayesian_changepoint.py

Phase 5 "done when" criteria (spec §12, §10): detected changepoints on a
synthetic piecewise-constant series fall within tolerance of the true ones.
"""

import numpy as np
import pytest

from models.bayesian_changepoint import BOCPD, NormalGammaParams


def _make_piecewise_constant_series(seed=0):
    """Three segments with distinct means (middle one also has distinct
    variance), separated by two KNOWN changepoints."""
    rng = np.random.RandomState(seed)
    seg1 = rng.normal(loc=0.0, scale=0.01, size=150)
    seg2 = rng.normal(loc=0.05, scale=0.03, size=150)  # mean AND variance shift
    seg3 = rng.normal(loc=-0.04, scale=0.01, size=150)
    x = np.concatenate([seg1, seg2, seg3])
    true_changepoints = [150, 300]
    return x, true_changepoints


def test_run_length_posterior_sums_to_one():
    x, _ = _make_piecewise_constant_series()
    bocpd = BOCPD(hazard_rate=1 / 100)
    result = bocpd.run(x)

    for t in range(1, len(x) + 1):
        row_sum = result["run_length_posterior"][t, : t + 1].sum()
        np.testing.assert_allclose(row_sum, 1.0, atol=1e-6)


def test_detects_changepoints_near_true_locations():
    x, true_changepoints = _make_piecewise_constant_series()
    bocpd = BOCPD(hazard_rate=1 / 100)
    detected = bocpd.detect_changepoints(x, threshold=0.2)

    tolerance = 10
    for true_cp in true_changepoints:
        nearby = [d for d in detected if abs(d - true_cp) <= tolerance]
        assert nearby, (
            f"No detected changepoint within {tolerance} steps of true changepoint "
            f"at {true_cp}. Detected: {list(detected)}"
        )


def test_no_majority_spurious_changepoints_in_stationary_series():
    """A stationary (no true changepoint) series should NOT yield a strong
    changepoint spike at most points -- some false positives are expected
    from a probabilistic method on noisy data, but not a majority."""
    rng = np.random.RandomState(0)
    x = rng.normal(loc=0.0, scale=0.01, size=300)

    bocpd = BOCPD(hazard_rate=1 / 100)
    result = bocpd.run(x)

    n_flagged = (result["changepoint_prob"] > 0.5).sum()
    assert n_flagged < len(x) * 0.1


def test_hazard_rate_controls_detection_sensitivity():
    """A higher hazard rate (shorter expected segment length) should flag
    changepoints at least as readily on the SAME stationary noise -- more
    false positives, directly following from the model's own prior."""
    rng = np.random.RandomState(0)
    x = rng.normal(loc=0.0, scale=0.01, size=300)

    low_hazard = BOCPD(hazard_rate=1 / 500).run(x)
    high_hazard = BOCPD(hazard_rate=1 / 20).run(x)

    n_low = (low_hazard["changepoint_prob"] > 0.3).sum()
    n_high = (high_hazard["changepoint_prob"] > 0.3).sum()
    assert n_high >= n_low


def test_invalid_hazard_rate_rejected():
    with pytest.raises(ValueError):
        BOCPD(hazard_rate=0.0)
    with pytest.raises(ValueError):
        BOCPD(hazard_rate=1.5)


def test_negative_recent_window_rejected():
    """Added during a coverage-driven refinement pass: this guard existed
    alongside hazard_rate's (both validated in __init__) but only
    hazard_rate had a test until now."""
    with pytest.raises(ValueError, match="recent_window"):
        BOCPD(hazard_rate=1 / 100, recent_window=-1)


def test_empty_series_rejected():
    with pytest.raises(ValueError):
        BOCPD(hazard_rate=1 / 100).run(np.array([]))


def test_numerical_underflow_falls_back_to_uniform_without_crashing():
    """Line-level coverage-driven addition: the `total <= 0 or not
    np.isfinite(total)` guard in BOCPD.run() is defensive-only ("cheap
    insurance" per its own comment) and not naturally reachable with any
    realistic input -- forcing it here via a mocked predictive density
    (rather than skipping it as untestable) confirms the fallback actually
    does what its comment claims: propagate a valid uniform distribution,
    not a crash or a silent NaN."""
    from unittest.mock import patch

    x = np.array([0.01, 0.02, -0.01, 0.03])
    with patch("models.bayesian_changepoint._student_t_pdf", return_value=np.array([0.0])):
        result = BOCPD(hazard_rate=1 / 100).run(x)

    assert np.all(np.isfinite(result["changepoint_prob"]))
    assert np.all(np.isfinite(result["run_length_posterior"]))
    # Every row of the posterior must still sum to 1 -- the whole point of
    # falling back to an explicit uniform distribution instead of leaving
    # a degenerate (all-zero, or NaN-producing) one in place.
    for t in range(1, len(x) + 1):
        np.testing.assert_allclose(result["run_length_posterior"][t, : t + 1].sum(), 1.0, atol=1e-9)


def test_custom_prior_is_used():
    x, _ = _make_piecewise_constant_series(seed=1)
    custom_prior = NormalGammaParams(mu0=0.0, kappa0=0.1, alpha0=2.0, beta0=0.001)
    result = BOCPD(hazard_rate=1 / 100, prior=custom_prior).run(x)
    assert result["changepoint_prob"].shape == (len(x),)
    assert np.all(np.isfinite(result["changepoint_prob"]))
