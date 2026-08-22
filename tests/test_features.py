"""
tests/test_features.py

Phase 1 "done when" criteria (spec §12): rolling features match
hand-computed values on a small fixture; no lookahead in any windowed
feature (explicit test).
"""

import numpy as np
import pandas as pd
import pytest

from data.features import (
    compute_features,
    compute_log_returns,
    compute_momentum,
    compute_rolling_volatility,
)


def test_log_returns_known_values():
    close = pd.Series([100.0, 110.0, 121.0, 108.9])
    returns = compute_log_returns(close)

    assert np.isnan(returns.iloc[0])
    np.testing.assert_allclose(returns.iloc[1], np.log(110 / 100), rtol=1e-10)
    np.testing.assert_allclose(returns.iloc[2], np.log(121 / 110), rtol=1e-10)
    np.testing.assert_allclose(returns.iloc[3], np.log(108.9 / 121), rtol=1e-10)


def test_rolling_volatility_known_values():
    returns = pd.Series([0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    vol = compute_rolling_volatility(returns, window=3, annualize=False)

    expected_first = np.std([0.01, -0.01, 0.01], ddof=1)  # pandas .std() default is sample std (ddof=1)
    np.testing.assert_allclose(vol.iloc[2], expected_first, rtol=1e-8)
    assert vol.iloc[:2].isna().all()  # warm-up rows (window not yet full) must be NaN


def test_rolling_volatility_annualization():
    returns = pd.Series([0.01, -0.01, 0.01, -0.01])
    raw = compute_rolling_volatility(returns, window=2, annualize=False)
    ann = compute_rolling_volatility(returns, window=2, annualize=True)
    ratio = (ann / raw).dropna()
    np.testing.assert_allclose(ratio, np.sqrt(252), rtol=1e-10)


def test_no_lookahead_bias():
    """
    A trailing window's value at row t must be UNCHANGED whether or not
    data after t exists. Explicit test the spec calls for (§11): mutate
    the future, confirm the past is untouched.
    """
    rng = np.random.RandomState(0)
    returns = pd.Series(rng.normal(0, 0.01, size=100))
    window = 10

    vol_full = compute_rolling_volatility(returns, window=window, annualize=False)

    cutoff = 60
    truncated_returns = returns.iloc[: cutoff + 1].copy()
    vol_truncated = compute_rolling_volatility(truncated_returns, window=window, annualize=False)
    pd.testing.assert_series_equal(vol_full.iloc[: cutoff + 1], vol_truncated, check_names=False)

    # Perturbing ONLY future values must change nothing at/before `cutoff`.
    perturbed = returns.copy()
    perturbed.iloc[cutoff + 1 :] = perturbed.iloc[cutoff + 1 :] + 10.0  # huge shock, future only
    vol_perturbed = compute_rolling_volatility(perturbed, window=window, annualize=False)
    pd.testing.assert_series_equal(vol_full.iloc[: cutoff + 1], vol_perturbed.iloc[: cutoff + 1])


def _make_synthetic_ohlcv(n=200, seed=1):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    rng = np.random.RandomState(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n)))
    return pd.DataFrame(
        {
            "open": close, "high": close * 1.001, "low": close * 0.999,
            "close": close, "volume": rng.randint(1_000_000, 2_000_000, size=n),
        },
        index=dates,
    )


def test_compute_features_scaler_fit_on_train_only():
    """
    The scaler's mean_/scale_ must reflect ONLY the training-period rows,
    not the full series -- fitting on everything would leak test-period
    statistics backward (spec §9, §11).
    """
    data = _make_synthetic_ohlcv(n=200, seed=1)
    # Shock only the back half with much higher volatility.
    tail = data.index[150:]
    data.loc[tail, "close"] = data.loc[tail, "close"] * (1 + 0.1 * np.sin(np.arange(len(tail))))

    train_end = data.index[100]
    _X, scaler, feature_frame = compute_features(data, window_vol=20, train_end=str(train_end))

    train_mask = feature_frame.index <= train_end
    manual_mean = feature_frame.loc[train_mask].values.mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, manual_mean, rtol=1e-8)

    # And it must NOT equal the full-series mean (otherwise this test wouldn't
    # actually be checking anything -- the shock ensures train != full).
    full_mean = feature_frame.values.mean(axis=0)
    assert not np.allclose(scaler.mean_, full_mean, rtol=1e-6)


def test_compute_features_rejects_train_end_before_all_data():
    """Added during a coverage-driven refinement pass: this guard existed
    but was never triggered by any test -- a train_end earlier than every
    row (after warm-up NaNs drop) must fail loudly, not silently fit the
    scaler on zero rows."""
    data = _make_synthetic_ohlcv(n=60, seed=6)
    with pytest.raises(ValueError, match="leaves zero training rows"):
        compute_features(data, window_vol=20, train_end="1999-01-01")


def test_compute_features_drops_warmup_nans():
    data = _make_synthetic_ohlcv(n=50, seed=2)
    X, _scaler, feature_frame = compute_features(data, window_vol=20, window_skew=20, window_volume_z=20)
    assert not np.isnan(X).any()
    assert not feature_frame.isna().any().any()


def test_compute_features_optional_columns_can_be_disabled():
    data = _make_synthetic_ohlcv(n=60, seed=3)
    X, _scaler, feature_frame = compute_features(data, window_vol=20, window_skew=None, window_volume_z=None)
    assert list(feature_frame.columns) == ["log_return", "volatility"]
    assert X.shape[1] == 2


def test_momentum_off_by_default():
    """window_momentum defaults to None -- the core pipeline stays exactly
    spec §5/§6.1 compliant unless a caller explicitly opts in (see this
    extension's docstring in data/features.py)."""
    data = _make_synthetic_ohlcv(n=60, seed=4)
    _X, _scaler, feature_frame = compute_features(data, window_vol=20)
    assert "momentum" not in feature_frame.columns


def test_momentum_known_values_and_no_lookahead():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.01])
    mom = compute_momentum(returns, window=3)

    assert mom.iloc[:2].isna().all()  # warm-up rows
    np.testing.assert_allclose(mom.iloc[2], np.mean([0.01, 0.02, -0.01]), rtol=1e-10)
    np.testing.assert_allclose(mom.iloc[3], np.mean([0.02, -0.01, 0.03]), rtol=1e-10)

    # Same no-lookahead contract as every other feature in this module (§11):
    # perturbing only future values must not change past momentum values.
    mom_truncated = compute_momentum(returns.iloc[:4], window=3)
    pd.testing.assert_series_equal(mom.iloc[:4], mom_truncated, check_names=False)


def test_momentum_included_when_requested():
    data = _make_synthetic_ohlcv(n=60, seed=5)
    X, _scaler, feature_frame = compute_features(data, window_vol=20, window_momentum=20)
    assert "momentum" in feature_frame.columns
    assert X.shape[1] == 5  # log_return, volatility, skew, volume_zscore, momentum
    assert not feature_frame["momentum"].isna().any()
