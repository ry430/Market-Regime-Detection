"""
dashboard/app.py

Streamlit dashboard for the market regime detection system (spec §6.9).

Run with (from the project root):
    streamlit run dashboard/app.py

Components (spec §6.9):
  - Price chart with background shaded by dominant regime
  - Stacked-area regime-probability-over-time chart, selectable per model
  - Model selector (HMM / GMM / K-Means / BOCPD changepoint overlay)
  - Number-of-regimes and ticker/date-range controls
  - The cross-model agreement view from §6.8
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Allow `streamlit run dashboard/app.py` to find sibling packages
# (data/, models/, labeling/, evaluation/, config.py) regardless of CWD.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import DEFAULT_CONFIG
from data.features import compute_features
from data.loader import load_ohlcv
from evaluation.agreement import (
    changepoint_agreement,
    label_transition_points,
    pairwise_agreement,
)
from labeling.regime_labeler import REGIME_LABELS, label_regimes
from models.bayesian_changepoint import BOCPD
from models.gmm_model import GMMRegimeModel
from models.hmm_model import HMMRegimeModel
from models.kmeans_model import KMeansRegimeModel

REGIME_FILL_COLORS = {
    "bull": "rgba(46, 160, 67, 0.18)",
    "bear": "rgba(218, 54, 51, 0.18)",
    "high_volatility": "rgba(240, 136, 62, 0.20)",
    "sideways": "rgba(110, 118, 129, 0.15)",
}
REGIME_LINE_COLORS = {
    "bull": "#2ea043",
    "bear": "#da3633",
    "high_volatility": "#f0883e",
    "sideways": "#6e7681",
}


def _shade_regimes(fig: go.Figure, timestamps: pd.DatetimeIndex, labels: np.ndarray) -> None:
    """Add a background rectangle for each contiguous same-label run."""
    if len(labels) == 0:
        return
    start_idx = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start_idx]:
            fig.add_vrect(
                x0=timestamps[start_idx],
                x1=timestamps[min(i, len(labels) - 1)],
                fillcolor=REGIME_FILL_COLORS.get(labels[start_idx], "rgba(128,128,128,0.10)"),
                line_width=0,
                layer="below",
            )
            start_idx = i


def _plot_probabilities(st, result, timestamps: pd.DatetimeIndex) -> None:
    fig = go.Figure()
    for label in REGIME_LABELS:
        # A raw state maps to exactly one label, but the reverse need not be
        # 1:1 (e.g. two different states could both be "high_volatility").
        # `s` IS the column index in `probabilities` by construction of
        # predict_proba (n_regimes columns, indexed 0..n_regimes-1) -- do
        # NOT re-derive a column position from a sorted/enumerated key list,
        # that silently mis-maps columns whenever a state never appears in
        # the hard-assignment output.
        cols = [s for s, lbl in result.state_to_label.items() if lbl == label]
        if not cols:
            continue
        y = result.probabilities[:, cols].sum(axis=1)
        fig.add_trace(
            go.Scatter(
                x=timestamps, y=y, mode="lines", name=label, stackgroup="one",
                line={"width": 0.5, "color": REGIME_LINE_COLORS[label]},
            )
        )
    calibration_note = "" if result.probabilities_are_calibrated else " (heuristic, not calibrated)"
    fig.update_layout(
        height=320,
        margin={"t": 30, "b": 10},
        yaxis_title=f"P(regime){calibration_note}",
        legend={"orientation": "h"},
    )
    st.plotly_chart(fig, width='stretch')


def _ensure_demo_data(data_dir: Path) -> Path:
    """
    Auto-generate synthetic demo data on first run if `data_dir` has no
    CSVs -- so a fresh deployment (Docker, Streamlit Community Cloud, a
    PaaS with an ephemeral filesystem, ...) with no pre-committed data
    still works with zero manual setup, instead of hitting the "OHLCV CSV
    path" dead end and st.stop()-ing (spec's own scope doesn't cover
    deployment, but a dashboard that only works after a manual CLI step
    isn't meaningfully deployable). Falls back to a writable temp directory
    if `data_dir` turns out to be read-only, which some container/PaaS
    filesystems mount the app code as.
    """
    if any(data_dir.glob("*.csv")):
        return data_dir

    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        probe = data_dir / ".write_test"
        probe.touch()
        probe.unlink()
        target_dir = data_dir
    except OSError:
        target_dir = Path(tempfile.gettempdir()) / "regime_detection_demo_data"

    from examples.generate_synthetic_data import main as generate_demo_data

    generate_demo_data(target_dir)
    return target_dir


def main():
    import streamlit as st  # imported inside main() so this module stays import-safe outside `streamlit run`

    icon_path = _PROJECT_ROOT / "docs" / "brand" / "icon.png"
    page_icon = str(icon_path) if icon_path.exists() else "\U0001F4C8"  # graceful fallback if brand assets were never generated
    st.set_page_config(page_title="Market Regime Detection", page_icon=page_icon, layout="wide")

    @st.cache_data(show_spinner=False)
    def _load_data(path: str) -> pd.DataFrame:
        return load_ohlcv(path)

    @st.cache_resource(show_spinner=True)
    def _fit_hmm(X: np.ndarray, n_regimes: int, seed: int):
        return HMMRegimeModel(n_regimes=n_regimes, random_state=seed).fit(X)

    @st.cache_resource(show_spinner=True)
    def _fit_gmm(X: np.ndarray, n_regimes: int, seed: int):
        return GMMRegimeModel(n_regimes=n_regimes, random_state=seed).fit(X)

    @st.cache_resource(show_spinner=True)
    def _fit_kmeans(X: np.ndarray, n_regimes: int, seed: int):
        return KMeansRegimeModel(n_regimes=n_regimes, random_state=seed).fit(X)

    @st.cache_data(show_spinner=True)
    def _run_bocpd(returns: np.ndarray, hazard_rate: float):
        return BOCPD(hazard_rate=hazard_rate).run(returns)

    st.title("Market Regime Detection")
    st.caption(
        "Research / exploratory tool. Regime labels are descriptive, not a trading signal on their "
        "own — see README.md §Scope. Demo data is synthetic (no live market-data connection in this "
        "environment); point “OHLCV CSV path” at any real OHLCV file to use real data."
    )

    with st.sidebar:
        st.header("Data")
        data_dir = _PROJECT_ROOT / "data"
        has_demo_data = data_dir.exists() and any(data_dir.glob("*.csv"))
        if not has_demo_data:
            with st.spinner("No demo data found — generating synthetic OHLCV data for first run..."):
                data_dir = _ensure_demo_data(data_dir)
        available = sorted(p.name for p in data_dir.glob("*.csv")) if data_dir.exists() else []
        if available:
            default_idx = available.index("synthetic_broad_market.csv") if "synthetic_broad_market.csv" in available else 0
            chosen = st.selectbox("Ticker / dataset", available, index=default_idx)
            data_path = str(data_dir / chosen)
        else:
            data_path = st.text_input("OHLCV CSV path", value="data/synthetic_broad_market.csv")

        try:
            data = _load_data(data_path)
        except Exception as e:  # noqa: BLE001 -- intentional: a user-supplied path can fail in ways load_ohlcv doesn't enumerate (missing file, bad columns, unparseable dates, ...); the UI's job here is to show *something* readable and stop, not to crash on whichever one it wasn't specifically catching
            st.error(f"Could not load '{data_path}': {e}")
            st.stop()

        min_date, max_date = data.index.min().date(), data.index.max().date()
        date_range = st.slider("Date range", min_value=min_date, max_value=max_date, value=(min_date, max_date))

        st.header("Features")
        window_vol = st.number_input("Volatility window (bars)", min_value=5, max_value=120, value=DEFAULT_CONFIG.window_vol)
        train_frac = st.slider("Training-period fraction (scaler fit only)", 0.1, 1.0, 0.6)

        st.header("Models")
        n_regimes = st.slider("Number of regimes", min_value=2, max_value=6, value=DEFAULT_CONFIG.n_regimes)
        seed = st.number_input("Random seed", min_value=0, value=42)
        model_choice = st.radio("Model to display", ["HMM", "GMM", "K-Means", "All (agreement view)"])

        st.header("BOCPD")
        hazard_rate = st.number_input(
            "Hazard rate (1 / expected segment length)",
            min_value=0.001, max_value=0.5, value=DEFAULT_CONFIG.bocpd_hazard_rate, format="%.4f",
        )
        show_bocpd = st.checkbox("Overlay BOCPD changepoints", value=True)

    mask = (data.index.date >= date_range[0]) & (data.index.date <= date_range[1])
    data_view = data.loc[mask]

    train_end_idx = min(int(len(data_view) * train_frac), len(data_view) - 1)
    if train_end_idx < window_vol + 2:
        st.warning("Selected range / training fraction is too small for the chosen volatility window. Widen the range.")
        st.stop()
    train_end = data_view.index[train_end_idx]

    X, _scaler, feature_frame = compute_features(data_view, window_vol=window_vol, train_end=str(train_end))
    timestamps = feature_frame.index
    returns = feature_frame["log_return"].values
    vol = feature_frame["volatility"].values
    price = data_view.loc[timestamps, "close"]

    with st.spinner("Fitting models..."):
        hmm = _fit_hmm(X, n_regimes, seed)
        gmm = _fit_gmm(X, n_regimes, seed)
        kmeans = _fit_kmeans(X, n_regimes, seed)

        results = {
            "HMM": label_regimes(hmm, X, timestamps, returns, vol, model_name="HMM"),
            "GMM": label_regimes(gmm, X, timestamps, returns, vol, model_name="GMM"),
            "K-Means": label_regimes(kmeans, X, timestamps, returns, vol, model_name="K-Means"),
        }

    bocpd_result = None
    if show_bocpd:
        with st.spinner("Running BOCPD..."):
            bocpd_result = _run_bocpd(returns, hazard_rate)

    # ---- Price chart with regime shading ----
    st.subheader("Price with regime overlay")
    shade_model = "HMM" if model_choice == "All (agreement view)" else model_choice
    result = results[shade_model]

    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=price.index, y=price.values, mode="lines", name="Close", line={"color": "#1f77b4"}))
    _shade_regimes(fig_price, timestamps, result.labels)

    if show_bocpd and bocpd_result is not None:
        cp_idx = np.where(bocpd_result["changepoint_prob"] > 0.3)[0]
        for idx in cp_idx:
            fig_price.add_vline(x=timestamps[idx], line_dash="dot", line_color="black", opacity=0.5)

    fig_price.update_layout(height=420, margin={"t": 30, "b": 10}, legend={"orientation": "h"})
    st.plotly_chart(fig_price, width='stretch')

    legend_html = " &nbsp;&nbsp; ".join(
        f'<span style="color:{REGIME_LINE_COLORS[l]}">\u25a0</span> {l}' for l in REGIME_LABELS
    )
    st.markdown(f"Shading (by {shade_model}): {legend_html}", unsafe_allow_html=True)
    if show_bocpd:
        st.caption("Dotted vertical lines: BOCPD-flagged changepoints (P(changepoint) > 0.3).")

    # ---- Regime probability over time ----
    st.subheader("Regime probability over time")
    if model_choice == "All (agreement view)":
        tabs = st.tabs(["HMM", "GMM", "K-Means"])
        for tab, name in zip(tabs, ["HMM", "GMM", "K-Means"]):
            with tab:
                _plot_probabilities(st, results[name], timestamps)
    else:
        _plot_probabilities(st, results[model_choice], timestamps)

    # ---- Cross-model agreement ----
    st.subheader("Cross-model agreement")
    st.caption(
        "ARI / NMI compare label sequences pairwise and are invariant to arbitrary label numbering "
        "(spec §6.2, §6.8) — near 1 means strong agreement, near 0 means no better than chance."
    )
    label_seqs = {name: r.labels for name, r in results.items()}
    st.dataframe(pairwise_agreement(label_seqs), width='stretch')

    if show_bocpd and bocpd_result is not None:
        st.subheader("BOCPD vs. classification-model transitions")
        st.caption("Do unrelated methods roughly agree on WHEN something shifted, even if they disagree on labeling nuances (spec §6.8)?")
        bocpd_cps = np.where(bocpd_result["changepoint_prob"] > 0.3)[0]
        transitions = {name: label_transition_points(r.labels) for name, r in results.items()}
        st.dataframe(changepoint_agreement(bocpd_cps, transitions, tolerance=5), width='stretch')

    with st.expander("Model / probability caveats (read before interpreting)"):
        st.markdown(
            "- **HMM** probabilities come from the forward-backward posterior — temporally smoothed "
            "('sticky') and directly comparable across time.\n"
            "- **GMM** probabilities are genuine soft-clustering posteriors but have **no persistence "
            "term** — expect more flickering between adjacent regimes than HMM, even when nothing "
            "really changed. Expected property difference, not a bug.\n"
            "- **K-Means** has no native probability output. What's shown is a **heuristic** (softmax "
            "over negative distance-to-centroid) — not a calibrated probability like GMM's or HMM's.\n"
            "- State/cluster indices are arbitrary before labeling and can permute between refits; "
            "only the labeled output (bull/bear/high_volatility/sideways) is comparable across models "
            "or across refits."
        )


if __name__ == "__main__":
    main()
