"""
examples/generate_synthetic_data.py

Generates synthetic OHLCV CSVs with EMBEDDED, KNOWN regime structure, used
as demo data for the dashboard and the end-to-end example script.

This project's scope (spec §1) is a research/analysis tool over historical
data, agnostic to the data source -- data/loader.py accepts any CSV shaped
like real OHLCV data. This generator exists only because the sandboxed
environment this was built in has no network access to a real market-data
provider. Swap in a real OHLCV CSV (any source, same 5 columns) for real
analysis -- nothing elsewhere in the codebase assumes synthetic data.

Output files are named `synthetic_*` deliberately, so they're never
mistaken for real tickers.

Run with (from the project root):
    python examples/generate_synthetic_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"

# Each segment: (regime_name, n_bars, daily_mean_return, daily_return_std).
# Concatenated in order to build one continuous synthetic price history.
# Numbers are illustrative (chosen to give ~balanced regime proportions,
# with high_volatility deliberately near the top ~25% of realized vol so
# the default 75th-percentile labeling threshold behaves sensibly), NOT
# calibrated to any real asset.
#
# Note on bull/sideways separation: with only single-day log returns as a
# feature (spec §5/§6.1 -- no smoothed momentum feature), distinguishing a
# LOW-drift bull market from a genuinely flat one is intrinsically the
# hardest of the four labels: daily noise dwarfs a small daily mean-return
# edge (e.g. +0.03%/day is a ~20% SNR-relevant annualized return, but is
# still tiny next to ~13% annualized daily vol). Bull segments below use a
# deliberately CALM, sustained-drift character (higher mean, tighter vol
# than a choppier real bull run might have) so the demo's recovered labels
# are legible; bear and high_volatility need no such adjustment -- both
# recover cleanly (>65-90% vs. ground truth) even at realistic parameters.
REGIME_SEGMENTS_TEMPLATE = [
    ("bull", 140, 0.0015, 0.0065),
    ("sideways", 90, 0.0001, 0.005),
    ("high_volatility", 110, -0.0004, 0.030),
    ("bear", 130, -0.0013, 0.012),
    ("bull", 150, 0.0014, 0.0070),
    ("high_volatility", 100, 0.0008, 0.033),
    ("sideways", 90, 0.0000, 0.0045),
    ("bull", 110, 0.0016, 0.0060),
    ("bear", 120, -0.0016, 0.013),
    ("high_volatility", 90, -0.0006, 0.028),
    ("sideways", 70, 0.0001, 0.005),
]


def _simulate_one_series(start_price: float, seed: int, segments=REGIME_SEGMENTS_TEMPLATE) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    all_returns, all_volumes, all_sigmas, all_regime_names = [], [], [], []
    for regime_name, n_bars, mu, sigma in segments:
        all_returns.append(rng.normal(mu, sigma, size=n_bars))
        # Volume: baseline scaled up when the segment's return volatility is
        # higher, plus its own noise -- a rough stand-in for the real
        # volume/volatility relationship, nothing more precise than that.
        base_volume = 2_000_000 * (1 + 6 * sigma)
        all_volumes.append(rng.lognormal(mean=np.log(base_volume), sigma=0.25, size=n_bars))
        all_sigmas.append(np.full(n_bars, sigma))
        all_regime_names.extend([regime_name] * n_bars)

    returns = np.concatenate(all_returns)
    volumes = np.concatenate(all_volumes)
    sigmas = np.concatenate(all_sigmas)

    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.empty_like(close)
    open_[0] = start_price
    open_[1:] = close[:-1]

    intraday_scale = np.clip(sigmas, 0.005, None)
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0, 1.0, size=len(close)) * intraday_scale)
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0, 1.0, size=len(close)) * intraday_scale)
    open_jitter = 1 + rng.uniform(-1, 1, size=len(close)) * intraday_scale * 0.3
    open_ = open_ * open_jitter

    dates = pd.bdate_range("2018-01-02", periods=len(close))

    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volumes.astype(int),
            # NOT part of standard OHLCV and NOT read by data/loader.py
            # (which selects only the canonical 5 columns) -- kept here
            # purely so examples/run_regime_detection_demo.py can report a
            # detected-vs-ground-truth sanity check. Real market data has
            # no such column.
            "true_regime": all_regime_names,
        }
    )


class _TickerParams(TypedDict):
    """Explicit per-key types so mypy doesn't unify start_price (float) and
    seed (int) into one common value type across the TICKERS dict below --
    which would silently break the seed: int parameter when unpacked via
    _simulate_one_series(**kwargs)."""

    start_price: float
    seed: int


TICKERS: dict[str, _TickerParams] = {
    "synthetic_broad_market.csv": {"start_price": 100.0, "seed": 42},
    "synthetic_tech_sector.csv": {"start_price": 50.0, "seed": 7},
    "synthetic_defensive_sector.csv": {"start_price": 75.0, "seed": 123},
}


def main(output_dir: Path | None = None) -> Path:
    """Generate all demo tickers into `output_dir` (default: the project's
    data/ folder). Returns the directory actually written to -- used both
    by the CLI (`python examples/generate_synthetic_data.py`) and by
    dashboard/app.py's first-run fallback, which may need to target a
    different, guaranteed-writable directory on some deployment platforms
    (see dashboard/app.py::_ensure_demo_data)."""
    target = output_dir or OUTPUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    for filename, kwargs in TICKERS.items():
        df = _simulate_one_series(**kwargs)
        out_path = target / filename
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df)} bars to {out_path}")
    return target


if __name__ == "__main__":
    main()
