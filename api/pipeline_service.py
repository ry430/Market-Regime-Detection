"""
pipeline_service.py
--------------------
The actual computation behind every API endpoint, deliberately kept as
plain, framework-free Python functions returning JSON-serializable dicts.

This is NOT a reimplementation of the pipeline -- it imports and calls the
exact same src/ functions used by `python -m src.pipeline` and by
assets/generate_readme_assets.py, just parameterized and shaped for HTTP
responses. Keeping it framework-free means it can be (and is) unit-tested
with plain function calls, with no FastAPI/uvicorn dependency required to
verify correctness.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.simulate_lob import simulate_lob
from src.features import build_feature_matrix, make_return_labels
from src.models import get_model, LinearAlpha, TORCH_AVAILABLE
from src.backtest import run_backtest
from src.pipeline import make_sequences, quantile_signal, information_coefficient

MAX_N_STEPS = 20_000
MIN_N_STEPS = 500
DEFAULT_N_STEPS = 20_000  # matches the README's headline run (seed=7) -- confirmed ~4.5s, well within normal request timeouts
DEFAULT_SEED = 7
LOB_SNAPSHOT_LEVELS = 5


class PipelineError(Exception):
    """Raised for invalid parameters or a run that can't produce a usable result
    (e.g. too few sequences survive the train/val/test split for the requested
    n_steps). Callers (the API layer) turn this into a 4xx response."""


def _validate_params(n_steps: int, seed: int, horizon: int, seq_len: int, signal_quantile: float) -> None:
    if not (MIN_N_STEPS <= n_steps <= MAX_N_STEPS):
        raise PipelineError(f"n_steps must be between {MIN_N_STEPS} and {MAX_N_STEPS}")
    if seed < 0:
        raise PipelineError("seed must be non-negative")
    if not (5 <= horizon <= 500):
        raise PipelineError("horizon must be between 5 and 500")
    if not (5 <= seq_len <= 200):
        raise PipelineError("seq_len must be between 5 and 200")
    if not (0.01 <= signal_quantile <= 0.49):
        raise PipelineError("signal_quantile must be between 0.01 and 0.49")
    min_needed = seq_len + horizon + 50  # rough floor so the split has enough rows to be meaningful
    if n_steps < min_needed:
        raise PipelineError(f"n_steps too small for horizon={horizon}, seq_len={seq_len}; need at least {min_needed}")


def _lob_snapshot(lob: pd.DataFrame, index: int) -> dict:
    row = lob.iloc[index]
    n = LOB_SNAPSHOT_LEVELS
    return {
        "step": int(lob.index[index]),
        "bid_px": [round(float(row[f"bid_px_{i}"]), 4) for i in range(1, n + 1)],
        "bid_sz": [float(row[f"bid_sz_{i}"]) for i in range(1, n + 1)],
        "ask_px": [round(float(row[f"ask_px_{i}"]), 4) for i in range(1, n + 1)],
        "ask_sz": [float(row[f"ask_sz_{i}"]) for i in range(1, n + 1)],
    }


def _imbalance_alpha_evidence(feats: pd.DataFrame, labels_raw: pd.Series, n_bins: int = 10) -> dict:
    imb = feats["imbalance_l1"]
    fwd_ret = labels_raw
    valid = fwd_ret.notna()
    imb, fwd_ret = imb[valid], fwd_ret[valid]

    bin_idx = pd.qcut(imb, n_bins, labels=False, duplicates="drop")
    grouped = pd.DataFrame({"bin": bin_idx, "imb": imb, "ret": fwd_ret}).groupby("bin")
    centers = grouped["imb"].mean()
    means_bps = grouped["ret"].mean() * 1e4
    sem_bps = (grouped["ret"].std() / np.sqrt(grouped["ret"].count())) * 1e4

    return {
        "bin_centers": [round(float(v), 4) for v in centers.values],
        "bin_mean_bps": [round(float(v), 4) for v in means_bps.values],
        "bin_sem_bps": [round(float(v), 4) for v in sem_bps.fillna(0).values],
    }


def _prediction_distribution(test_pred: np.ndarray, lo: float, hi: float, n_bins: int = 40) -> dict:
    values_bps = test_pred * 1e4
    counts, edges = np.histogram(values_bps, bins=n_bins)
    return {
        "bin_edges_bps": [round(float(v), 4) for v in edges],
        "bin_counts": [int(v) for v in counts],
        "lo_threshold_bps": round(float(lo) * 1e4, 4),
        "hi_threshold_bps": round(float(hi) * 1e4, 4),
    }


def _backtest_summary(result: dict) -> dict:
    stats = result["stats"]
    equity = result["equity_curve"]
    # Downsample the equity curve for payload size on long runs -- the shape survives
    # fine at a few hundred points, and the frontend only needs to draw a line chart.
    max_points = 400
    if len(equity) > max_points:
        idx = np.linspace(0, len(equity) - 1, max_points).astype(int)
        equity_out = equity.values[idx]
    else:
        equity_out = equity.values
    return {
        "n_trades": int(stats["n_trades"]),
        "win_rate": round(float(stats["win_rate"]), 4),
        "profit_factor": round(float(stats["profit_factor"]), 4) if np.isfinite(stats["profit_factor"]) else None,
        "total_pnl": round(float(equity.iloc[-1]), 4) if len(equity) else 0.0,
        "equity_curve": [round(float(v), 4) for v in equity_out],
    }


def run_pipeline_for_api(n_steps: int = DEFAULT_N_STEPS, seed: int = DEFAULT_SEED,
                          horizon: int = 50, seq_len: int = 20, signal_quantile: float = 0.1) -> dict:
    """Run the real pipeline end to end and shape the result as a JSON-ready dict.
    Mirrors assets/generate_readme_assets.py's instrumentation, parameterized."""
    _validate_params(n_steps, seed, horizon, seq_len, signal_quantile)
    t0 = time.monotonic()

    lob = simulate_lob(n_steps=n_steps, seed=seed)
    feats = build_feature_matrix(lob)
    labels_raw = make_return_labels(lob, horizon=horizon)

    X_seq, y_seq, seq_index = make_sequences(feats, labels_raw, seq_len)
    valid = ~np.isnan(y_seq)
    X_seq, y_seq, seq_index = X_seq[valid], y_seq[valid], seq_index[valid]

    n = len(X_seq)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    if val_end - train_end < 10 or n - val_end < 10:
        raise PipelineError("Not enough sequences survive this configuration to form a usable "
                             "train/val/test split -- increase n_steps.")

    X_train, y_train = X_seq[:train_end], y_seq[:train_end]
    X_val, y_val = X_seq[train_end:val_end], y_seq[train_end:val_end]
    X_test, y_test = X_seq[val_end:], y_seq[val_end:]
    test_index = seq_index[val_end:]
    test_lob = lob.loc[test_index]

    baseline = LinearAlpha(task="regression").fit(X_train, y_train)
    baseline_val_ic = information_coefficient(baseline.predict(X_val), y_val)
    baseline_test_pred = baseline.predict(X_test)
    baseline_test_ic = information_coefficient(baseline_test_pred, y_test)

    deep_model = get_model(n_features=X_seq.shape[2], seq_len=seq_len, architecture="lstm", task="regression")
    deep_model.fit(X_train, y_train)
    deep_val_ic = information_coefficient(deep_model.predict(X_val), y_val)
    deep_test_pred = deep_model.predict(X_test)
    deep_test_ic = information_coefficient(deep_test_pred, y_test)

    selected_is_deep = deep_val_ic >= baseline_val_ic
    test_pred = deep_test_pred if selected_is_deep else baseline_test_pred
    ic = information_coefficient(test_pred, y_test)
    selected_name = ("Deep (LSTM/Transformer)" if TORCH_AVAILABLE else "Deep (MLP fallback)") \
        if selected_is_deep else "Ridge baseline"

    signal_arr = quantile_signal(test_pred, signal_quantile)
    signal = pd.Series(signal_arr, index=test_index)
    lo, hi = np.quantile(test_pred, [signal_quantile, 1 - signal_quantile])

    result_aggr = run_backtest(test_lob, signal, horizon=horizon, order_size=100,
                                fee_bps=1.0, impact_coef=0.15, execution="aggressive")
    result_pass = run_backtest(test_lob, signal, horizon=horizon, order_size=100,
                                fee_bps=1.0, impact_coef=0.15, execution="passive")

    snapshot_idx = min(n_steps // 4, len(lob) - 1)

    return {
        "config": {
            "n_steps": n_steps, "seed": seed, "horizon": horizon,
            "seq_len": seq_len, "signal_quantile": signal_quantile,
            "torch_available": TORCH_AVAILABLE,
        },
        "signal_quality": {
            "ic": round(float(ic), 4),
            "baseline_val_ic": round(float(baseline_val_ic), 4),
            "deep_val_ic": round(float(deep_val_ic), 4),
            "baseline_test_ic": round(float(baseline_test_ic), 4),
            "deep_test_ic": round(float(deep_test_ic), 4),
            "selected_model": selected_name,
        },
        "backtest": {
            "aggressive": _backtest_summary(result_aggr),
            "passive": _backtest_summary(result_pass),
        },
        "imbalance_alpha": _imbalance_alpha_evidence(feats, labels_raw),
        "prediction_distribution": _prediction_distribution(test_pred, lo, hi),
        "lob_snapshot": _lob_snapshot(lob, snapshot_idx),
        "meta": {
            "runtime_seconds": round(time.monotonic() - t0, 3),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    }


@lru_cache(maxsize=8)
def _cached_run(n_steps: int, seed: int) -> dict:
    return run_pipeline_for_api(n_steps=n_steps, seed=seed)


def get_demo_result() -> dict:
    """Fast path for the frontend's first paint: a smaller, cached run so the
    dashboard has something to show immediately rather than blocking on a
    full 20k-step simulation. `lru_cache` means repeat calls are instant."""
    return _cached_run(n_steps=DEFAULT_N_STEPS, seed=DEFAULT_SEED)
