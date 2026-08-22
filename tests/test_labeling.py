"""
tests/test_labeling.py

Phase 4 "done when" criteria (spec §12): synthetic bull/bear/high-vol/
sideways segments get the correct label, for all three classification
model outputs, via the ONE shared labeling function (spec §6.6).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from labeling.regime_labeler import (
    BEAR,
    BULL,
    HIGH_VOL,
    SIDEWAYS,
    build_state_to_label_map,
    label_regimes,
)
from models.gmm_model import GMMRegimeModel
from models.hmm_model import HMMRegimeModel
from models.kmeans_model import KMeansRegimeModel


def _make_four_regime_fixture(seed=0, n_per_regime=200):
    """
    Synthetic (return, volatility) pairs, four clearly-separated clusters,
    one per target regime, laid out contiguously in time so an HMM's
    temporal structure also has something real to find:
      bull:      high mean return,       low volatility
      bear:      low (negative) mean return, low volatility
      high_vol:  ~zero mean return,       VERY high volatility
      sideways:  ~zero mean return,       low volatility
    """
    rng = np.random.RandomState(seed)

    def block(mean_ret, mean_vol, n):
        ret = rng.normal(mean_ret, 0.005, size=n)
        vol = rng.normal(mean_vol, 0.01, size=n)
        return np.column_stack([ret, vol])

    bull_block = block(0.015, 0.10, n_per_regime)
    bear_block = block(-0.015, 0.10, n_per_regime)
    high_vol_block = block(0.0, 0.60, n_per_regime)
    sideways_block = block(0.0, 0.10, n_per_regime)

    X_raw = np.vstack([bull_block, bear_block, high_vol_block, sideways_block])
    true_regime = (
        [BULL] * n_per_regime + [BEAR] * n_per_regime + [HIGH_VOL] * n_per_regime + [SIDEWAYS] * n_per_regime
    )
    timestamps = pd.date_range("2020-01-01", periods=len(X_raw), freq="B")
    returns = X_raw[:, 0]
    volatility = X_raw[:, 1]

    # STANDARDIZE before fitting, matching production data/features.py
    # behavior and the spec's explicit warning (§5, §11): GMM/K-Means (and
    # to a lesser extent HMM's numerical stability) are scale-sensitive --
    # volatility here ranges up to 0.60 while returns sit near +/-0.015, so
    # skipping this step lets volatility dominate the fit and starves the
    # models of the very information (the return dimension) that
    # distinguishes bull from bear. `returns`/`volatility` stay RAW/
    # unstandardized, as label_regimes() requires (spec §6.6).
    X = StandardScaler().fit_transform(X_raw)
    return X, returns, volatility, timestamps, np.array(true_regime)


@pytest.mark.parametrize(
    "model_cls, kwargs",
    [
        (HMMRegimeModel, {"n_restarts": 5}),
        (GMMRegimeModel, {}),
        (KMeansRegimeModel, {}),
    ],
)
def test_labeling_recovers_known_regimes(model_cls, kwargs):
    X, returns, vol, timestamps, true_regime = _make_four_regime_fixture()

    model = model_cls(n_regimes=4, random_state=42, **kwargs).fit(X)
    result = label_regimes(model, X, timestamps, returns, vol, high_vol_percentile=75, model_name=model_cls.__name__)

    # Per-regime accuracy: for each TRUE regime block, what fraction of its
    # points got the matching predicted label? Majority-correct, not 100%
    # exact match -- a handful of boundary points can legitimately go
    # either way even with correct labeling logic.
    for regime in (BULL, BEAR, HIGH_VOL, SIDEWAYS):
        true_mask = true_regime == regime
        frac_correct = (result.labels[true_mask] == regime).mean()
        assert frac_correct > 0.8, (
            f"{model_cls.__name__}: only {frac_correct:.0%} of true '{regime}' points were labeled '{regime}'"
        )


def test_state_to_label_only_uses_known_labels():
    X, returns, vol, timestamps, _true_regime = _make_four_regime_fixture()
    model = GMMRegimeModel(n_regimes=4, random_state=42).fit(X)
    result = label_regimes(model, X, timestamps, returns, vol)

    assert set(result.state_to_label.values()) <= {BULL, BEAR, HIGH_VOL, SIDEWAYS}
    for s in np.unique(model.predict(X)):
        assert s in result.state_to_label


def test_labeling_is_identical_rule_across_models():
    """Spec §6.6: labels must mean the same thing regardless of which model
    produced them -- verified here by checking the SAME shared function is
    what each model output is routed through (not per-model logic)."""
    X, returns, vol, timestamps, _true_regime = _make_four_regime_fixture(seed=1)

    hmm = HMMRegimeModel(n_regimes=4, n_restarts=5, random_state=1).fit(X)
    gmm = GMMRegimeModel(n_regimes=4, random_state=1).fit(X)

    hmm_result = label_regimes(hmm, X, timestamps, returns, vol)
    gmm_result = label_regimes(gmm, X, timestamps, returns, vol)

    # Both should agree with ground truth on the clearly-separated fixture,
    # and therefore with each other, on the vast majority of points.
    agree_frac = (hmm_result.labels == gmm_result.labels).mean()
    assert agree_frac > 0.75


def test_high_vol_percentile_threshold_is_global_not_per_state():
    """A degenerate 1-state case: build_state_to_label_map must not force a
    label based on a within-model ranking when nothing clears the GLOBAL
    volatility percentile threshold (spec §6.6)."""
    rng = np.random.RandomState(0)
    # Single low-volatility state only -- nothing should be forced to high_volatility.
    raw_states = np.zeros(100, dtype=int)
    returns = rng.normal(0.0, 0.001, size=100)
    volatility = rng.normal(0.05, 0.005, size=100)

    mapping = build_state_to_label_map(raw_states, returns, volatility, high_vol_percentile=75)
    assert mapping[0] != HIGH_VOL


def test_label_regimes_rejects_misaligned_lengths():
    X = np.zeros((10, 2))
    timestamps = pd.date_range("2020-01-01", periods=10)
    model = KMeansRegimeModel(n_regimes=2, random_state=0).fit(np.random.RandomState(0).randn(50, 2))
    with pytest.raises(ValueError):
        label_regimes(model, X, timestamps, returns=np.zeros(9), volatility=np.zeros(10))
