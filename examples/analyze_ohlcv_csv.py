"""Fit regime models to a user-provided OHLCV CSV and create a local report.

Examples (run from the project root):
    python examples/analyze_ohlcv_csv.py --input path/to/ohlcv.csv
    python examples/analyze_ohlcv_csv.py --input path/to/NQ.csv --sample-days 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.features import compute_features
from data.loader import REQUIRED_COLUMNS, _normalize_columns
from labeling.regime_labeler import label_regimes
from models.gmm_model import GMMRegimeModel
from models.hmm_model import HMMRegimeModel
from models.kmeans_model import KMeansRegimeModel

DEFAULT_CHUNK_SIZE = 250_000
MODEL_SEED = 42


def _column_map(columns: list[str]) -> dict[str, str]:
    mapping = {column.strip().lower().replace(" ", "_"): column for column in columns}
    aliases = {
        "datetime": "timestamp",
        "date": "timestamp",
        "adj_close": "adj_close",
        "adjclose": "adj_close",
    }
    if "date" in mapping and "time" in mapping:
        mapping["date"] = mapping["date"]
    else:
        for alias, canonical in aliases.items():
            if alias in mapping and canonical not in mapping:
                mapping[canonical] = mapping[alias]
    return mapping


def _date_values(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip()
    if text.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(text, format="%Y%m%d").dt.normalize()
    return pd.to_datetime(text).dt.normalize()


def _canonical_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    chunk = _normalize_columns(chunk)
    if "timestamp" not in chunk.columns:
        raise ValueError("CSV must contain a timestamp/date column or separate Date and Time columns.")

    missing = [column for column in REQUIRED_COLUMNS if column not in chunk.columns]
    if missing:
        raise ValueError(f"CSV is missing required OHLCV columns: {missing}")

    result = chunk[["timestamp", *REQUIRED_COLUMNS]].copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    if result["timestamp"].isna().any():
        raise ValueError("CSV timestamps must not contain missing values.")
    for column in REQUIRED_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("CSV contains blank or non-numeric OHLCV values.")
    return result


def load_ohlcv_csv(
    path: str | Path,
    sample_days: int | None = None,
    seed: int = 20261221,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Load OHLCV CSV; optionally select a reproducible consecutive date window."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    columns = pd.read_csv(path, nrows=0).columns.tolist()
    mapping = _column_map(columns)
    date_time_pair = "date" in mapping and "time" in mapping
    timestamp_source = None if date_time_pair else mapping.get("timestamp")
    date_source = mapping.get("date") if date_time_pair else timestamp_source
    if date_source is None:
        raise ValueError("CSV must have timestamp/date or separate Date and Time columns.")

    missing = [column for column in REQUIRED_COLUMNS if column not in mapping]
    if missing:
        raise ValueError(f"CSV is missing required OHLCV columns: {missing}")

    selected_dates: list[pd.Timestamp] = []
    if sample_days is not None:
        if sample_days < 1:
            raise ValueError("--sample-days must be a positive integer.")
        observed: set[pd.Timestamp] = set()
        for chunk in pd.read_csv(
            path,
            usecols=[date_source],
            chunksize=chunk_size,
        ):
            observed.update(_date_values(chunk[date_source]).tolist())
        unique_dates = sorted(observed)
        if len(unique_dates) < sample_days:
            raise ValueError(
                f"Requested {sample_days} sample dates, but the CSV has only "
                f"{len(unique_dates)} unique dates."
            )
        start_count = len(unique_dates) - sample_days + 1
        start = int(np.random.default_rng(seed).integers(0, start_count))
        selected_dates = unique_dates[start : start + sample_days]

    usecols = [mapping[column] for column in REQUIRED_COLUMNS]
    if date_time_pair:
        usecols.extend([mapping["date"], mapping["time"]])
    else:
        usecols.append(timestamp_source)

    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size):
        if selected_dates:
            if date_time_pair:
                chunk_dates = _date_values(chunk[mapping["date"]])
            else:
                chunk_dates = pd.to_datetime(chunk[timestamp_source], errors="raise").dt.normalize()
            chunk = chunk.loc[chunk_dates.isin(selected_dates)]
            if chunk.empty:
                continue
        parts.append(_canonical_chunk(chunk))

    if not parts:
        raise ValueError("No OHLCV rows were loaded from the CSV.")
    data = pd.concat(parts, ignore_index=True)
    data = data.drop_duplicates(subset="timestamp", keep="first")
    data = data.sort_values("timestamp").set_index("timestamp")
    data.index.name = "timestamp"
    if not data.index.is_monotonic_increasing or data.empty:
        raise ValueError("Loaded OHLCV rows must have a non-empty, chronological timestamp index.")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be greater than zero.")
    if (data["high"] < data["low"]).any():
        raise ValueError("OHLC data contains rows where high is lower than low.")
    return data, selected_dates


def _plot_html(
    price: pd.Series,
    timestamps: pd.DatetimeIndex,
    result,
    title: str,
) -> str:
    colors = {
        "bull": "rgba(46,160,67,0.20)",
        "bear": "rgba(218,54,51,0.20)",
        "high_volatility": "rgba(240,136,62,0.24)",
        "sideways": "rgba(110,118,129,0.18)",
    }
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=price.index,
        y=price.values,
        mode="lines",
        name="Close",
        line={"color": "#1f77b4", "width": 1.2},
    ))
    start = 0
    labels = result.labels
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            fig.add_vrect(
                x0=timestamps[start],
                x1=timestamps[min(i, len(labels) - 1)],
                fillcolor=colors[labels[start]],
                line_width=0,
                layer="below",
            )
            start = i

    palette = {
        "bull": "#2ea043",
        "bear": "#da3633",
        "high_volatility": "#f0883e",
        "sideways": "#6e7681",
    }
    for label in ("bull", "bear", "high_volatility", "sideways"):
        states = [state for state, name in result.state_to_label.items() if name == label]
        if states:
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=result.probabilities[:, states].sum(axis=1),
                mode="lines",
                name=f"P({label})",
                yaxis="y2",
                line={"color": palette[label], "width": 1},
            ))
    fig.update_layout(
        title=title,
        height=680,
        hovermode="x unified",
        xaxis_title="Timestamp (as provided)",
        yaxis={"title": "Close"},
        yaxis2={
            "title": "HMM posterior probability",
            "overlaying": "y",
            "side": "right",
            "range": [0, 1],
            "showgrid": False,
        },
        legend={"orientation": "h"},
        margin={"l": 60, "r": 70, "t": 70, "b": 60},
    )
    return fig.to_html(full_html=False, include_plotlyjs="inline")


def analyze(
    data: pd.DataFrame,
    output_dir: Path,
    sample_dates: list[pd.Timestamp],
    regimes: int,
    window: int,
    seed: int,
) -> None:
    if len(data) < max(100, window * 4):
        raise ValueError(
            f"Only {len(data)} OHLCV rows were loaded; use a larger sample "
            f"(at least {max(100, window * 4)} rows recommended)."
        )
    median_interval = data.index.to_series().diff().dropna().median()
    intraday = median_interval < pd.Timedelta(days=1)
    train_end = data.index[int(len(data) * 0.6)]
    X, _, feature_frame = compute_features(
        data,
        window_vol=window,
        window_skew=window,
        window_volume_z=window,
        annualize_vol=not intraday,
        train_end=train_end,
    )
    timestamps = feature_frame.index
    returns = feature_frame["log_return"].to_numpy()
    volatility = feature_frame["volatility"].to_numpy()

    with threadpool_limits(limits=1):
        hmm = HMMRegimeModel(
            n_regimes=regimes,
            n_iter=300,
            n_restarts=3,
            random_state=seed,
        ).fit(X)
        gmm = GMMRegimeModel(
            n_regimes=regimes,
            n_init=10,
            random_state=seed,
        ).fit(X)
        kmeans = KMeansRegimeModel(
            n_regimes=regimes,
            n_init=10,
            random_state=seed,
        ).fit(X)

    models = {"HMM": hmm, "GMM": gmm, "K-Means": kmeans}
    results = {
        name: label_regimes(
            model,
            X,
            timestamps,
            returns,
            volatility,
            model_name=name,
        )
        for name, model in models.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    per_row = pd.DataFrame(index=timestamps)
    per_row["close"] = data.loc[timestamps, "close"]
    per_row["log_return"] = returns
    per_row["volatility"] = volatility
    for name, result in results.items():
        per_row[f"{name}_state"] = result.raw_states
        per_row[f"{name}_regime"] = result.labels
        for state in range(regimes):
            per_row[f"{name}_prob_state_{state}"] = result.probabilities[:, state]
    per_row.to_csv(output_dir / "model_results.csv")

    summary_rows = []
    for name, model in models.items():
        result = results[name]
        row = {
            "model": name,
            "state_to_label": str(result.state_to_label),
            "n_transitions": int(np.count_nonzero(result.labels[1:] != result.labels[:-1])),
            "probabilities_calibrated": result.probabilities_are_calibrated,
        }
        if name == "HMM":
            row.update({"log_likelihood": hmm.score(X), "BIC": hmm.bic(X)})
        elif name == "GMM":
            row.update({"log_likelihood": np.nan, "BIC": gmm.bic(X)})
        else:
            row.update({"log_likelihood": np.nan, "BIC": np.nan})
        for label in ("bull", "bear", "sideways", "high_volatility"):
            row[f"{label}_percent"] = float(np.mean(result.labels == label) * 100)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "model_summary.csv", index=False)

    comparisons = []
    for first, second in (("HMM", "GMM"), ("HMM", "K-Means"), ("GMM", "K-Means")):
        comparisons.append({
            "model_a": first,
            "model_b": second,
            "adjusted_rand_score": adjusted_rand_score(
                results[first].labels, results[second].labels
            ),
            "normalized_mutual_info": normalized_mutual_info_score(
                results[first].labels, results[second].labels
            ),
        })
    agreement = pd.DataFrame(comparisons)
    agreement.to_csv(output_dir / "model_agreement.csv", index=False)

    counts = pd.Series(results["HMM"].labels).value_counts()
    distribution = pd.DataFrame({
        "regime": counts.index,
        "bars": counts.values,
        "percent": counts.values * 100 / len(results["HMM"].labels),
    })
    distribution.to_csv(output_dir / "hmm_regime_distribution.csv", index=False)

    source_dates = pd.DataFrame({
        "selected_date": [date.date().isoformat() for date in sample_dates]
    })
    source_dates.to_csv(output_dir / "selected_dates.csv", index=False)

    summary_html = summary.to_html(index=False, border=0, classes="table", float_format=lambda x: f"{x:.4f}")
    agreement_html = agreement.to_html(index=False, border=0, classes="table", float_format=lambda x: f"{x:.4f}")
    distribution_html = distribution.to_html(index=False, border=0, classes="table", float_format=lambda x: f"{x:.2f}")
    date_text = ", ".join(date.date().isoformat() for date in sample_dates) if sample_dates else "All input rows"
    title = f"OHLCV Regime Report — {len(data):,} bars"
    chart_html = _plot_html(
        data.loc[timestamps, "close"],
        timestamps,
        results["HMM"],
        title,
    )
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#24292f;margin:0}}
main{{max-width:1180px;margin:auto;padding:30px 24px 60px}}h1{{margin-bottom:5px}}h2{{margin-top:38px}}
.muted{{color:#57606a}}.note{{background:#fff8c5;border:1px solid #d4a72c;border-radius:8px;padding:14px 18px}}
.table{{border-collapse:collapse;width:100%;margin:12px 0 22px;display:block;overflow-x:auto}}
.table th,.table td{{border:1px solid #d0d7de;padding:7px 9px;text-align:left;white-space:nowrap}}
.links a{{display:inline-block;margin:4px 8px 4px 0;padding:8px 12px;border:1px solid #d0d7de;border-radius:6px;color:#0969da;text-decoration:none}}
</style></head><body><main>
<h1>{title}</h1><p class="muted">Rows: {len(data):,} raw | {len(X):,} after feature warm-up | Dates: {date_text} | Median interval: {median_interval}</p>
<div class="note"><strong>Research use only.</strong> Regime labels are descriptive, model-derived, and not a trading signal or evidence of predictive performance. The HMM posterior is smoothed using the full analyzed sequence and is not a causal live probability.</div>
<h2>Method</h2><ul>
<li>Four features: log return, trailing {window}-bar volatility, trailing {window}-bar skew, and trailing {window}-bar volume z-score. Volatility annualization: {"off (intraday interval)" if intraday else "on (daily-or-slower interval)"}.</li>
<li>Scaler fit only through the chronological 60% cutoff ({train_end}); models are then fit on the full analyzed period.</li>
<li>{regimes} regimes; Gaussian HMM full covariance, up to 300 EM iterations and 3 restarts; GMM and K-Means each use 10 initializations. Seed: {seed}.</li>
<li>Labels use the shared return/volatility labeler. ARI and NMI compare model assignments; neither is an accuracy score against external ground truth.</li>
</ul>
<h2>HMM regime distribution</h2>{distribution_html}
{chart_html}
<h2>Model summary</h2>{summary_html}
<h2>Pairwise model agreement</h2>{agreement_html}
<h2>Limitations</h2><ul>
<li>Short windows may not contain enough evidence for stable estimates; state labels and frequencies may change with another sample or fit.</li>
<li>Intraday seasonal effects are not normalized. Exchange closures and missing bars are not imputed.</li>
<li>BOCPD is not run by this CSV report command because the current implementation uses O(T²) memory and computation.</li>
</ul>
<h2>Downloads</h2><div class="links">
<a href="model_results.csv" download>Per-bar states, probabilities, and features</a>
<a href="model_summary.csv" download>Model summary</a>
<a href="model_agreement.csv" download>ARI/NMI comparison</a>
<a href="hmm_regime_distribution.csv" download>HMM regime counts</a>
<a href="selected_dates.csv" download>Selected dates</a>
</div></main></body></html>"""
    (output_dir / "index.html").write_text(report, encoding="utf-8")
    print(f"Report: {output_dir / 'index.html'}")
    print(f"Loaded bars: {len(data):,}; feature rows: {len(X):,}; dates: {date_text}")
    print(summary.to_string(index=False))
    print(agreement.to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to an OHLCV CSV file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/csv_analysis"),
        help="Directory for the standalone HTML report and CSV results.",
    )
    parser.add_argument(
        "--sample-days",
        type=int,
        help="Analyze a reproducible random block of this many consecutive observed dates.",
    )
    parser.add_argument("--seed", type=int, default=20261221, help="Seed used for random date-window selection.")
    parser.add_argument("--model-seed", type=int, default=MODEL_SEED, help="Seed used for model initialization.")
    parser.add_argument("--regimes", type=int, default=4, help="Number of regimes/clusters (2-6 recommended).")
    parser.add_argument("--window", type=int, default=20, help="Trailing feature window in bars.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="CSV rows per loading chunk.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not 2 <= args.regimes <= 6:
        raise ValueError("--regimes must be between 2 and 6.")
    if args.window < 2:
        raise ValueError("--window must be at least 2.")
    data, sample_dates = load_ohlcv_csv(
        args.input,
        sample_days=args.sample_days,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )
    analyze(
        data,
        args.output_dir,
        sample_dates,
        args.regimes,
        args.window,
        args.model_seed,
    )


if __name__ == "__main__":
    main()
