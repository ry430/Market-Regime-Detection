"""
data/features.py

Feature engineering for regime detection: log returns, rolling realized
volatility, optional rolling skew, and a volume z-score.

CRITICAL: every rolling computation here uses a TRAILING, right-aligned
window (pandas' `.rolling()` default) -- a centered window would leak
future observations into the "current" row and bias every downstream model
with lookahead bias. Never pass `center=True` in this file. See spec §11.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import DEFAULT_CONFIG

TRADING_DAYS_PER_YEAR = 252


def compute_log_returns(close: pd.Series) -> pd.Series:
    """Log returns: ln(P_t / P_{t-1}). First value is NaN by construction."""
    return np.log(close / close.shift(1))


def compute_rolling_volatility(returns: pd.Series, window: int, annualize: bool = True) -> pd.Series:
    """
    Trailing, right-aligned rolling standard deviation of returns.
    `returns.rolling(window)` is trailing by default in pandas (the window
    ends at, and includes, the current row) -- do not pass `center=True`.
    """
    vol = returns.rolling(window=window, min_periods=window).std()
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    return vol


def compute_rolling_skew(returns: pd.Series, window: int) -> pd.Series:
    """Trailing rolling skewness of returns."""
    return returns.rolling(window=window, min_periods=window).skew()


def compute_volume_zscore(volume: pd.Series, window: int) -> pd.Series:
    """Trailing rolling z-score of volume: (volume - trailing mean) / trailing std."""
    mean = volume.rolling(window=window, min_periods=window).mean()
    std = volume.rolling(window=window, min_periods=window).std()
    return (volume - mean) / std


def compute_features(
    data: pd.DataFrame,
    window_vol: int = DEFAULT_CONFIG.window_vol,
    window_skew: Optional[int] = 20,
    window_volume_z: Optional[int] = 20,
    annualize_vol: bool = True,
    train_end: Optional[Union[str, pd.Timestamp]] = None,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """
    Build the model-ready feature matrix from an OHLCV DataFrame (as
    returned by data/loader.py::load_ohlcv).

    Parameters
    ----------
    data : pd.DataFrame
        Indexed by timestamp, columns open/high/low/close/volume.
    window_vol, window_skew, window_volume_z : int or None
        Trailing window lengths. Set window_skew / window_volume_z to None
        to drop those optional features (spec §5: skew and volume z-score
        are optional; volatility is not).
    annualize_vol : bool
        Multiply rolling std by sqrt(252) to express volatility on an
        annualized scale.
    train_end : str or Timestamp, optional
        If given, the StandardScaler is fit ONLY on rows with timestamp
        <= train_end (the training period), then applied to the full
        series -- this avoids leaking test-period statistics into the
        scaler (spec §9, §11). If omitted, the scaler is fit on every row
        passed in (fine for one-off recovery tests on synthetic data;
        NOT fine for a real backtest -- always pass train_end there).
    scaler : StandardScaler, optional
        Pass an already-fitted scaler to transform new data with existing
        training statistics instead of fitting a new one -- needed at
        refit/inference time so a live model is never paired with a
        differently-fit scaler (spec §9).

    Returns
    -------
    X : np.ndarray, shape (n_valid_samples, n_features)
        Standardized feature matrix, NaN warm-up rows dropped.
    scaler : StandardScaler
        The (fitted) scaler used -- persist this alongside the model.
        A model paired with the wrong scaler silently produces nonsense.
    feature_frame : pd.DataFrame
        The SAME values as X but UNSTANDARDIZED, indexed by timestamp and
        with column names -- convenient for inspection, plotting, and for
        labeling/regime_labeler.py, which needs real return/volatility
        units, not z-scores.
    """
    close = data["close"]
    returns = compute_log_returns(close)

    feature_cols = {"log_return": returns}
    feature_cols["volatility"] = compute_rolling_volatility(returns, window_vol, annualize=annualize_vol)

    if window_skew is not None:
        feature_cols["skew"] = compute_rolling_skew(returns, window_skew)

    if window_volume_z is not None:
        feature_cols["volume_zscore"] = compute_volume_zscore(data["volume"], window_volume_z)

    feature_frame = pd.DataFrame(feature_cols, index=data.index)

    # Warm-up rows (rolling windows not yet full) are NaN by construction --
    # drop rather than impute, so no synthetic values enter the fit.
    feature_frame = feature_frame.dropna(how="any")

    if scaler is None:
        scaler = StandardScaler()
        if train_end is not None:
            train_mask = feature_frame.index <= pd.Timestamp(train_end)
            if train_mask.sum() == 0:
                raise ValueError(
                    f"train_end={train_end} leaves zero training rows after "
                    "dropping warm-up NaNs -- pick a later cutoff or check "
                    "the date format."
                )
            scaler.fit(feature_frame.loc[train_mask].values)
        else:
            scaler.fit(feature_frame.values)

    X = scaler.transform(feature_frame.values)

    return X, scaler, feature_frame
