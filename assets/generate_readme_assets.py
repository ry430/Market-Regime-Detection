"""
generate_readme_assets.py
--------------------------
Runs THIS REPO'S OWN src/ pipeline (simulate_lob -> features -> models ->
backtest) with the identical configuration as `python -m src.pipeline`
(seed=7, N_STEPS=20,000) and renders every README chart from its actual
output. Nothing here is mocked, hand-drawn, or fabricated -- every number
and shape comes from executing the real code.

Run from the project root: python3 assets/generate_readme_assets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.simulate_lob import simulate_lob
from src.features import build_feature_matrix, make_return_labels
from src.models import get_model, LinearAlpha, TORCH_AVAILABLE
from src.backtest import run_backtest
from src.pipeline import (
    make_sequences, quantile_signal, information_coefficient,
    SEQ_LEN, HORIZON, N_STEPS, SIGNAL_QUANTILE,
)

OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- palette --
BG = "#0B0E14"
PANEL = "#0F1420"
GRID = "#262C3B"
TEXT = "#E8E6E0"
MUTED = "#8A8F98"
AMBER = "#E8A33D"
CYAN = "#4FD1C5"
GREEN = "#3FBF7F"
RED = "#E5484D"
PURPLE = "#B18CFF"

MONO = "DejaVu Sans Mono"
plt.rcParams.update({
    "font.family": MONO,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
    "legend.labelcolor": TEXT,
    "savefig.facecolor": BG,
    "axes.grid": True,
    "axes.axisbelow": True,
})


def style_axes(ax, title, subtitle=None):
    ax.set_title(title, fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=28 if subtitle else 10)
    if subtitle:
        ax.text(0.0, 1.06, subtitle, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(labelsize=9)


def footer(fig, note):
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=7.5, color=MUTED, family=MONO)


def savefig(fig, name, note):
    footer(fig, note)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  wrote assets/{name}")


REAL_NOTE = "REAL OUTPUT \u2014 this repo's own src/ pipeline, seed=7, N_STEPS=20,000 (same as `python -m src.pipeline`)"


# ------------------------------------------------------ run real pipeline --
print(f"Running the real pipeline: simulate_lob(n_steps={N_STEPS:,}, seed=7) ...")
lob = simulate_lob(n_steps=N_STEPS, seed=7)

print("Engineering features (src/features.py)...")
feats = build_feature_matrix(lob)
labels_raw = make_return_labels(lob, horizon=HORIZON)

X_seq, y_seq, seq_index = make_sequences(feats, labels_raw, SEQ_LEN)
valid = ~np.isnan(y_seq)
X_seq, y_seq, seq_index = X_seq[valid], y_seq[valid], seq_index[valid]

n = len(X_seq)
train_end = int(n * 0.6)
val_end = int(n * 0.8)
X_train, y_train = X_seq[:train_end], y_seq[:train_end]
X_val, y_val = X_seq[train_end:val_end], y_seq[train_end:val_end]
X_test, y_test = X_seq[val_end:], y_seq[val_end:]
test_index = seq_index[val_end:]
test_lob = lob.loc[test_index]

print("Training Ridge baseline (src/models.py: LinearAlpha)...")
baseline = LinearAlpha(task="regression").fit(X_train, y_train)
baseline_val_ic = information_coefficient(baseline.predict(X_val), y_val)
baseline_test_pred = baseline.predict(X_test)
baseline_test_ic = information_coefficient(baseline_test_pred, y_test)

print(f"Training deep model (torch available: {TORCH_AVAILABLE})...")
deep_model = get_model(n_features=X_seq.shape[2], seq_len=SEQ_LEN, architecture="lstm", task="regression")
deep_model.fit(X_train, y_train)
deep_val_ic = information_coefficient(deep_model.predict(X_val), y_val)
deep_test_pred = deep_model.predict(X_test)
deep_test_ic = information_coefficient(deep_test_pred, y_test)

selected_is_deep = deep_val_ic >= baseline_val_ic
test_pred = deep_test_pred if selected_is_deep else baseline_test_pred
ic = information_coefficient(test_pred, y_test)
selected_name = "Deep (MLP fallback)" if selected_is_deep else "Ridge baseline"
print(f"  baseline_val_ic={baseline_val_ic:.4f}  deep_val_ic={deep_val_ic:.4f}  -> selected: {selected_name}")
print(f"  out-of-sample IC = {ic:.4f}")

signal_arr = quantile_signal(test_pred, SIGNAL_QUANTILE)
signal = pd.Series(signal_arr, index=test_index)

print("Backtesting both execution styles (src/backtest.py)...")
result_aggr = run_backtest(test_lob, signal, horizon=HORIZON, order_size=100,
                            fee_bps=1.0, impact_coef=0.15, execution="aggressive")
result_pass = run_backtest(test_lob, signal, horizon=HORIZON, order_size=100,
                            fee_bps=1.0, impact_coef=0.15, execution="passive")
print(f"  aggressive: {result_aggr['stats']}")
print(f"  passive:    {result_pass['stats']}")
print("\nPipeline run complete -- generating charts from this exact run's data.\n")


# --------------------------------------------------- 1. LOB depth ladder --
def chart_lob_snapshot():
    """A real simulated order-book snapshot: per-level depth ladder + cumulative depth curve."""
    snap = lob.iloc[6000]
    n_levels = 5
    bid_px = [snap[f"bid_px_{i}"] for i in range(1, n_levels + 1)]
    bid_sz = [snap[f"bid_sz_{i}"] for i in range(1, n_levels + 1)]
    ask_px = [snap[f"ask_px_{i}"] for i in range(1, n_levels + 1)]
    ask_sz = [snap[f"ask_sz_{i}"] for i in range(1, n_levels + 1)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4))

    prices = list(reversed(bid_px)) + ask_px
    y = np.arange(len(prices))
    sizes = [-s for s in reversed(bid_sz)] + ask_sz
    colors = [GREEN] * n_levels + [RED] * n_levels
    ax1.barh(y, sizes, color=colors, height=0.65)
    ax1.axvline(0, color=TEXT, linewidth=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"${p:.2f}" for p in prices])
    ax1.set_xlabel("Resting size (bid \u2190  |  \u2192 ask)")
    style_axes(ax1, "Order Book Depth Ladder", f"one simulated snapshot, t={lob.index[6000]:,}")

    cum_bid_px = list(reversed(bid_px))
    cum_bid_sz = np.cumsum(list(reversed(bid_sz)))
    cum_ask_px = ask_px
    cum_ask_sz = np.cumsum(ask_sz)
    ax2.step(cum_bid_px, cum_bid_sz, where="post", color=GREEN, linewidth=2)
    ax2.fill_between(cum_bid_px, cum_bid_sz, step="post", color=GREEN, alpha=0.18)
    ax2.step(cum_ask_px, cum_ask_sz, where="pre", color=RED, linewidth=2)
    ax2.fill_between(cum_ask_px, cum_ask_sz, step="pre", color=RED, alpha=0.18)
    ax2.set_xlabel("Price ($)")
    ax2.set_ylabel("Cumulative depth")
    ax2.ticklabel_format(useOffset=False, style="plain", axis="x")
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax2.tick_params(axis="x", labelsize=8, labelrotation=20)
    style_axes(ax2, "Cumulative Market Depth", "same snapshot")

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    savefig(fig, "01_lob_snapshot.png",
            "REAL OUTPUT \u2014 one snapshot from simulate_lob(seed=7); depths are the actual simulated resting sizes")


# ------------------------------------------------ 2. price + imbalance ---
def chart_price_and_imbalance():
    window = slice(3000, 5000)
    mid = lob["mid_price"].iloc[window]
    imb = feats["imbalance_l1"].iloc[window]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.6), height_ratios=[1.6, 1], sharex=True)
    fig.subplots_adjust(hspace=0.5)

    ax1.plot(mid.index, mid.values, color=AMBER, linewidth=1.1)
    ax1.set_ylabel("Mid price ($)")
    style_axes(ax1, "Simulated Mid-Price Path", "src/simulate_lob.py :: jump-diffusion + order-flow-imbalance drift")

    ax2.fill_between(imb.index, imb.values, 0, where=(imb.values >= 0), color=GREEN, alpha=0.5, linewidth=0)
    ax2.fill_between(imb.index, imb.values, 0, where=(imb.values < 0), color=RED, alpha=0.5, linewidth=0)
    ax2.axhline(0, color=GRID, linewidth=0.8)
    ax2.set_ylabel("L1 imbalance")
    ax2.set_xlabel("Event step")
    style_axes(ax2, "Level-1 Order Imbalance", "src/features.py :: order_imbalance_features()")

    savefig(fig, "02_price_and_imbalance.png", REAL_NOTE + " \u2014 steps 3,000\u20135,000")


# --------------------------------------------- 3. imbalance -> alpha -----
def chart_imbalance_alpha():
    """The core evidence question: is there actually learnable signal in the
    engineered features, before any model gets involved?"""
    imb = feats["imbalance_l1"]
    fwd_ret = labels_raw
    valid = fwd_ret.notna()
    imb, fwd_ret = imb[valid], fwd_ret[valid]

    n_bins = 10
    bin_idx = pd.qcut(imb, n_bins, labels=False, duplicates="drop")
    grouped = pd.DataFrame({"bin": bin_idx, "imb": imb, "ret": fwd_ret}).groupby("bin")
    bin_centers = grouped["imb"].mean()
    bin_means = grouped["ret"].mean() * 1e4  # bps
    bin_sem = (grouped["ret"].std() / np.sqrt(grouped["ret"].count())) * 1e4

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    colors = [GREEN if v >= 0 else RED for v in bin_means.values]
    ax.bar(range(len(bin_means)), bin_means.values, yerr=bin_sem.values,
           color=colors, width=0.65, capsize=3, error_kw={"ecolor": MUTED, "linewidth": 1})
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_xticks(range(len(bin_centers)))
    ax.set_xticklabels([f"{v:+.2f}" for v in bin_centers.values], rotation=0, fontsize=8)
    ax.set_xlabel("Level-1 order imbalance (decile bin center)")
    ax.set_ylabel(f"Mean {HORIZON}-step forward return (bps)")
    style_axes(ax, "Is the Injected Alpha Actually Learnable?",
               "full dataset, decile-binned \u00b1 SEM \u2014 src/features.py imbalance_l1 vs. src/features.py make_return_labels()")

    savefig(fig, "03_imbalance_alpha_evidence.png", REAL_NOTE)


# ------------------------------------------- 4. prediction distribution --
def chart_prediction_distribution():
    lo, hi = np.quantile(test_pred, [SIGNAL_QUANTILE, 1 - SIGNAL_QUANTILE])

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    n, bins, patches = ax.hist(test_pred * 1e4, bins=60, color=CYAN, alpha=0.85, edgecolor=BG, linewidth=0.4)
    for patch, left_edge in zip(patches, bins[:-1]):
        if left_edge / 1e4 <= lo or left_edge / 1e4 >= hi:
            patch.set_facecolor(AMBER)
    ax.axvline(lo * 1e4, color=AMBER, linewidth=1.6, linestyle="--")
    ax.axvline(hi * 1e4, color=AMBER, linewidth=1.6, linestyle="--")
    box = dict(boxstyle="round,pad=0.3", facecolor=PANEL, edgecolor=GRID, linewidth=0.8)
    ax.annotate(f"trade thresholds\n(bottom/top {SIGNAL_QUANTILE:.0%})", xy=(lo * 1e4, ax.get_ylim()[1]),
                xytext=(10, -10), textcoords="offset points", color=AMBER, fontsize=8.5, va="top", bbox=box)

    ax.set_xlabel(f"Predicted {HORIZON}-step forward return (bps)")
    ax.set_ylabel("Count (test set)")
    style_axes(ax, f"Out-of-Sample Prediction Distribution  \u2014  IC = {ic:.3f}",
               f"src/pipeline.py :: quantile_signal()  \u2014  selected model: {selected_name}")

    savefig(fig, "04_prediction_distribution.png", REAL_NOTE)


# ----------------------------------------------- 5. model comparison -----
def chart_model_comparison():
    models_lbl = ["Ridge\n(baseline)", "MLP\n(deep fallback)"]
    val_ics = [baseline_val_ic, deep_val_ic]
    test_ics = [baseline_test_ic, deep_test_ic]

    x = np.arange(2)
    w = 0.32
    fig, ax = plt.subplots(figsize=(9, 5.9))

    val_colors = [AMBER if not selected_is_deep else MUTED, AMBER if selected_is_deep else MUTED]
    test_colors = [CYAN if not selected_is_deep else "#3A4152", CYAN if selected_is_deep else "#3A4152"]

    ax.bar(x - w / 2, val_ics, w, label="Validation IC (used for model selection)", color=val_colors)
    ax.bar(x + w / 2, test_ics, w, label="Test IC (out-of-sample, informational only)", color=test_colors)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(models_lbl)
    ax.set_ylabel("Information Coefficient")
    ax.set_ylim(0, max(val_ics + test_ics) * 1.45)
    style_axes(ax, "Model Selection: Deep Model vs. Linear Baseline",
               "src/pipeline.py :: selects by validation IC, never by test IC (no peeking)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5, frameon=False, ncol=1)

    winner_x = 0 if not selected_is_deep else 1
    ax.annotate("selected", xy=(winner_x - w / 2, val_ics[winner_x]), xytext=(0, 28),
                textcoords="offset points", color=AMBER, fontsize=10, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=AMBER))

    savefig(fig, "05_model_comparison.png", REAL_NOTE)


# ------------------------------------------------ 6. equity curves -------
def chart_equity_curves():
    aggr_eq = result_aggr["equity_curve"]
    pass_eq = result_pass["equity_curve"]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(range(len(aggr_eq)), aggr_eq.values, color=RED, linewidth=1.8, label="Aggressive (taker)")
    ax.plot(range(len(pass_eq)), pass_eq.values, color=GREEN, linewidth=1.8, label="Passive (maker)")
    ax.axhline(0, color=GRID, linewidth=1, linestyle="--")
    ax.fill_between(range(len(aggr_eq)), aggr_eq.values, 0, color=RED, alpha=0.08)
    ax.fill_between(range(len(pass_eq)), pass_eq.values, 0, color=GREEN, alpha=0.10)

    ax.set_xlabel("Test-set step")
    ax.set_ylabel("Cumulative PnL ($)")
    style_axes(ax, "Backtest: Execution Style Comparison", "src/backtest.py :: run_backtest()  \u2014  fees + market-impact slippage")
    ax.legend(loc="lower left", fontsize=9.5, frameon=False)

    aggr_s, pass_s = result_aggr["stats"], result_pass["stats"]
    ax.text(0.985, 0.97, f"Aggressive: {aggr_s['n_trades']} trades \u00b7 {aggr_s['win_rate']:.1%} win rate \u00b7 "
                          f"PF {aggr_s['profit_factor']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=RED)
    ax.text(0.985, 0.91, f"Passive:    {pass_s['n_trades']} trades \u00b7 {pass_s['win_rate']:.1%} win rate \u00b7 "
                          f"PF {pass_s['profit_factor']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=GREEN)

    savefig(fig, "06_equity_curves.png", REAL_NOTE)


# ------------------------------------------------------------- banner ----
def chart_hero_banner():
    """Pure branding -- not tied to module output, so no data footer here."""
    fig, ax = plt.subplots(figsize=(12, 2.6))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 1200)
    ax.set_ylim(0, 260)
    ax.invert_yaxis()
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    for gy in (60, 120, 180):
        ax.plot([0, 1200], [gy, gy], color=GRID, linewidth=0.7, zorder=0)
    for gx in (700, 880, 1060):
        ax.plot([gx, gx], [0, 260], color=GRID, linewidth=0.7, zorder=0)

    ax.text(30, 92, "LOB-Alpha", fontsize=46, fontweight="bold", color="#F3F1EC",
            family="DejaVu Sans", va="baseline")
    ax.text(32, 132, "M I C R O S T R U C T U R E   A L P H A", fontsize=15.5, fontweight="bold",
            color=AMBER, family=MONO, va="baseline")
    ax.plot([32, 452], [148, 148], color=AMBER, linewidth=2.5, alpha=0.85, zorder=1)
    ax.text(30, 182, "Feature Engineering . Sequence Models . Quantile Signals", fontsize=11.5,
            color=MUTED, family=MONO, va="baseline")
    ax.text(30, 204, "Cost-Aware Backtesting . Ridge vs. LSTM/Transformer", fontsize=11.5,
            color=MUTED, family=MONO, va="baseline")
    ax.text(30, 236, "$ python -m src.pipeline", fontsize=11, color=CYAN, family=MONO, va="baseline")

    # order-book depth ladder motif on the right ~40%
    x0 = 740
    n_levels = 6
    row_h = 26
    top_y = 40
    bid_sizes = np.array([190, 240, 170, 300, 155, 210])
    ask_sizes = np.array([210, 160, 260, 150, 220, 175])
    max_sz = max(bid_sizes.max(), ask_sizes.max())
    scale = 150 / max_sz
    center_x = x0 + 190

    for i in range(n_levels):
        y = top_y + i * row_h
        bw = bid_sizes[i] * scale
        aw = ask_sizes[i] * scale
        ax.add_patch(plt.Rectangle((center_x - bw, y), bw, row_h - 5, color=GREEN, alpha=0.85, zorder=2))
        ax.add_patch(plt.Rectangle((center_x, y), aw, row_h - 5, color=RED, alpha=0.85, zorder=2))
    ax.plot([center_x, center_x], [top_y - 4, top_y + n_levels * row_h], color=TEXT, linewidth=1.2, zorder=3)

    # cumulative depth curve echo, below the ladder
    base_y = top_y + n_levels * row_h + 30
    bid_cum = np.cumsum(bid_sizes[::-1]) * (60 / bid_sizes.sum())
    ask_cum = np.cumsum(ask_sizes) * (60 / ask_sizes.sum())
    bx = np.linspace(x0, center_x - 10, n_levels)
    ax_ = np.linspace(center_x + 10, x0 + 420, n_levels)
    ax.step(bx, base_y - bid_cum, where="post", color=GREEN, linewidth=2, zorder=2)
    ax.step(ax_, base_y - ask_cum, where="pre", color=RED, linewidth=2, zorder=2)
    ax.plot([center_x, center_x], [base_y - 65, base_y], color=GRID, linewidth=1, zorder=1)

    ax.text(x0, 26, "ORDER BOOK", fontsize=10, color=MUTED, family=MONO, va="baseline")

    fig.savefig(OUT / "banner.png", dpi=170, bbox_inches="tight", pad_inches=0.15, facecolor=BG)
    plt.close(fig)
    print("  wrote assets/banner.png")


if __name__ == "__main__":
    chart_lob_snapshot()
    chart_price_and_imbalance()
    chart_imbalance_alpha()
    chart_prediction_distribution()
    chart_model_comparison()
    chart_equity_curves()
    chart_hero_banner()
    print("\nAll charts generated.")
