"""
docs/generate_readme_visuals.py

Generates every chart embedded in README.md from the ACTUAL fitted pipeline
(synthetic demo data -> features -> HMM/GMM/K-Means/BOCPD -> labeling) --
nothing here is mocked or hand-drawn. Re-run this any time the models,
labeling rule, or demo data change, so the README never goes stale:

    python docs/generate_readme_visuals.py

Outputs land in docs/images/. A shared style (colors, type, spines) is
defined once below so the whole set reads as one consistent figure system.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from data.loader import load_ohlcv
from data.features import compute_features
from models.hmm_model import HMMRegimeModel
from models.gmm_model import GMMRegimeModel
from models.kmeans_model import KMeansRegimeModel
from models.bayesian_changepoint import BOCPD
from labeling.regime_labeler import label_regimes, REGIME_LABELS
from evaluation.agreement import pairwise_agreement

OUT_DIR = Path(__file__).resolve().parent / "images"
DATA_PATH = _PROJECT_ROOT / "data" / "synthetic_broad_market.csv"
SEED = 42
N_REGIMES = 4

# ---------------------------------------------------------------- style ---
# Editorial, research-note palette: grounded in the real finance-chart
# convention (green=bull/red=bear/amber=high-vol/gray=sideways), executed
# in deep/muted tones rather than neon. Serif display type (Lora) for
# titles gives a "research note" register distinct from generic
# sans-everywhere AI-chart defaults; a clean grotesque (TeX Gyre Heros)
# carries axes/legends/labels at small sizes.
INK = "#1C1B1A"
PAPER = "#FAFAF8"
GRID = "#E8E5DF"
MUTED = "#8A8680"

REGIME_COLOR = {
    "bull": "#1B7A4D",
    "bear": "#B23A2E",
    "high_volatility": "#C9750C",
    "sideways": "#8A8680",
}
REGIME_FILL_ALPHA = 0.16
REGIME_DISPLAY_NAME = {
    "bull": "Bull",
    "bear": "Bear",
    "high_volatility": "High volatility",
    "sideways": "Sideways",
}

plt.rcParams.update(
    {
        "font.family": "TeX Gyre Heros",
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "font.size": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    }
)
TITLE_FONT = {"family": "Lora", "weight": "medium", "size": 16, "color": INK}
EYEBROW_FONT = {"family": "TeX Gyre Heros", "size": 9.5, "color": MUTED}


def style_title(ax, eyebrow: str, title: str):
    ax.text(0, 1.14, eyebrow.upper(), transform=ax.transAxes, fontdict=EYEBROW_FONT, ha="left")
    ax.text(0, 1.03, title, transform=ax.transAxes, fontdict=TITLE_FONT, ha="left")


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(axis="x", visible=False)


def shade_regimes(ax, timestamps, labels, y0, y1):
    if len(labels) == 0:
        return
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            ax.axvspan(
                timestamps[start], timestamps[min(i, len(labels) - 1)],
                ymin=0, ymax=1, color=REGIME_COLOR.get(labels[start], MUTED),
                alpha=REGIME_FILL_ALPHA, lw=0,
            )
            start = i


def regime_legend_handles():
    return [Patch(facecolor=REGIME_COLOR[r], edgecolor="none", alpha=0.55, label=REGIME_DISPLAY_NAME[r]) for r in REGIME_LABELS]


def savefig(fig, name, pad=0.35):
    fig.savefig(OUT_DIR / name, dpi=220, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"  wrote {name}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_ohlcv(DATA_PATH)
    train_end = data.index[int(len(data) * 0.6)]
    X, scaler, ff = compute_features(data, window_vol=20, train_end=str(train_end))
    timestamps = ff.index
    returns = ff["log_return"].values
    vol = ff["volatility"].values
    price = data.loc[timestamps, "close"]

    print("Fitting models...")
    hmm = HMMRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)
    gmm = GMMRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)
    kmeans = KMeansRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)

    results = {
        "HMM": label_regimes(hmm, X, timestamps, returns, vol, model_name="HMM"),
        "GMM": label_regimes(gmm, X, timestamps, returns, vol, model_name="GMM"),
        "K-Means": label_regimes(kmeans, X, timestamps, returns, vol, model_name="K-Means"),
    }

    print("Running BOCPD...")
    bocpd = BOCPD(hazard_rate=1 / 250)
    bocpd_result = bocpd.run(returns)
    bocpd_cps = np.where(bocpd_result["changepoint_prob"] > 0.3)[0]

    raw = pd.read_csv(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    true_regime = raw.set_index("timestamp")["true_regime"].reindex(timestamps)
    accuracy = {name: (r.labels == true_regime.values).mean() for name, r in results.items()}

    print("Rendering figures...")
    fig_hero(price, timestamps, results["HMM"], bocpd_cps)
    fig_cross_model(price, timestamps, results)
    fig_probability_persistence(timestamps, results["HMM"], results["GMM"])
    fig_bocpd_mechanism(timestamps, bocpd_result, bocpd_cps)
    fig_feature_space(ff, results["HMM"])
    fig_model_comparison(results, accuracy)

    print(f"\nAll figures written to {OUT_DIR}")


# ------------------------------------------------------------- figures ---

def fig_hero(price, timestamps, result, bocpd_cps):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    style_title(ax, "Price with detected regimes · HMM", "Where the market was, and what state it was likely in")

    shade_regimes(ax, timestamps, result.labels, price.min(), price.max())
    ax.plot(price.index, price.values, color=INK, lw=1.3)

    for idx in bocpd_cps:
        ax.axvline(timestamps[idx], color=INK, lw=0.7, ls=(0, (1, 2)), alpha=0.45)

    ax.set_ylabel("Close")
    date_axis(ax)
    handles = regime_legend_handles() + [
        plt.Line2D([0], [0], color=INK, lw=0.7, ls=(0, (1, 2)), alpha=0.6, label="BOCPD changepoint")
    ]
    ax.legend(handles=handles, loc="upper left", ncol=5, bbox_to_anchor=(0, -0.14), handlelength=1.3, columnspacing=1.3)
    ax.margins(x=0.01)
    savefig(fig, "hero_price_regimes.png")


def fig_cross_model(price, timestamps, results):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True)
    style_title(axes[0], "Same data, three lenses", "HMM, GMM, and K-Means don't fully agree — that's the point (see §Scope)")

    for ax, name in zip(axes, ["HMM", "GMM", "K-Means"]):
        result = results[name]
        shade_regimes(ax, timestamps, result.labels, price.min(), price.max())
        ax.plot(price.index, price.values, color=INK, lw=1.1)
        ax.text(0.008, 0.90, name, transform=ax.transAxes, fontdict={"family": "Lora", "size": 12, "color": INK}, va="top")
        ax.set_ylabel("Close")

    date_axis(axes[-1])
    fig.legend(
        handles=regime_legend_handles(), loc="lower center", ncol=4,
        bbox_to_anchor=(0.5, -0.02), frameon=False,
    )
    for ax in axes:
        ax.margins(x=0.01)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    savefig(fig, "cross_model_comparison.png")


def fig_probability_persistence(timestamps, hmm_result, gmm_result):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True)
    style_title(axes[0], "Persistence vs. flickering · spec §3", "HMM's transition structure gives it memory; GMM treats every day as independent")

    for ax, result, name in zip(axes, [hmm_result, gmm_result], ["HMM (temporal — \u201csticky\u201d)", "GMM (i.i.d. — flickers by design)"]):
        bottom = np.zeros(len(timestamps))
        for label in REGIME_LABELS:
            cols = [s for s, lbl in result.state_to_label.items() if lbl == label]
            if not cols:
                continue
            y = result.probabilities[:, cols].sum(axis=1)
            ax.fill_between(timestamps, bottom, bottom + y, color=REGIME_COLOR[label], alpha=0.75, lw=0)
            bottom += y
        ax.text(0.008, 0.90, name, transform=ax.transAxes, fontdict={"family": "Lora", "size": 11.5, "color": INK}, va="top")
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(regime)")

    date_axis(axes[-1])
    fig.legend(handles=regime_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    savefig(fig, "probability_persistence.png")


def fig_bocpd_mechanism(timestamps, bocpd_result, bocpd_cps):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    style_title(axes[0], "Bayesian online change point detection", "Run length resets (\u201csawtooth\u201d) mark where the return distribution shifted")

    map_rl = bocpd_result["map_run_length"]
    axes[0].plot(timestamps, map_rl, color=INK, lw=1.1)
    axes[0].fill_between(timestamps, 0, map_rl, color=INK, alpha=0.06, lw=0)
    axes[0].set_ylabel("MAP run length\n(days since last shift)")

    cp = bocpd_result["changepoint_prob"]
    axes[1].plot(timestamps, cp, color="#C9750C", lw=1.0)
    axes[1].axhline(0.3, color=INK, lw=0.7, ls=(0, (3, 2)), alpha=0.5)
    axes[1].text(timestamps[5], 0.33, "detection threshold", fontsize=8.5, color=MUTED, family="TeX Gyre Heros")
    axes[1].set_ylabel("P(recent\nchangepoint)")
    axes[1].set_ylim(0, 1.05)

    for idx in bocpd_cps:
        for ax in axes:
            ax.axvline(timestamps[idx], color=INK, lw=0.6, ls=(0, (1, 2)), alpha=0.35)

    date_axis(axes[-1])
    fig.tight_layout()
    savefig(fig, "bocpd_mechanism.png")


def fig_feature_space(feature_frame, result):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    style_title(ax, "Why the labeler calls it what it calls it", "Return vs. volatility, colored by labeled regime (spec §6.6's 2D summary)")

    x = feature_frame["log_return"].values * 100
    y = feature_frame["volatility"].values * 100
    for label in REGIME_LABELS:
        mask = result.labels == label
        if mask.sum() == 0:
            continue
        ax.scatter(x[mask], y[mask], s=11, color=REGIME_COLOR[label], alpha=0.55, edgecolor="none", label=REGIME_DISPLAY_NAME[label])

    ax.axvline(0, color=MUTED, lw=0.7, alpha=0.6)
    ax.set_xlabel("Daily log return (%)")
    ax.set_ylabel("Rolling annualized volatility (%)")
    ax.legend(loc="upper left", markerscale=2.2)
    savefig(fig, "feature_space.png")


def fig_model_comparison(results, accuracy):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    style_title(ax1, "Quantifying the comparison", "Ground-truth match (synthetic data only) and pairwise agreement")

    names = list(accuracy.keys())
    vals = [accuracy[n] * 100 for n in names]
    bar_colors = ["#1C1B1A", "#5B5850", "#ADA99F"]
    bars = ax1.bar(names, vals, color=bar_colors, width=0.55)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=10, family="TeX Gyre Heros", color=INK)
    ax1.set_ylabel("Accuracy vs. synthetic\nground truth")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="x", visible=False)

    label_seqs = {n: r.labels for n, r in results.items()}
    agree = pairwise_agreement(label_seqs)
    mat = pd.DataFrame(np.eye(3), index=names, columns=names)
    for _, row in agree.iterrows():
        mat.loc[row["model_a"], row["model_b"]] = row["adjusted_rand_score"]
        mat.loc[row["model_b"], row["model_a"]] = row["adjusted_rand_score"]

    im = ax2.imshow(mat.values, cmap="Greens", vmin=0, vmax=1)
    ax2.set_xticks(range(3)); ax2.set_xticklabels(names)
    ax2.set_yticks(range(3)); ax2.set_yticklabels(names)
    for i in range(3):
        for j in range(3):
            v = mat.values[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center",
                      color="white" if v > 0.55 else INK, fontsize=10.5, family="TeX Gyre Heros")
    ax2.set_title("Adjusted Rand Index\n(pairwise label agreement)", fontdict={"family": "TeX Gyre Heros", "size": 10.5, "color": MUTED}, pad=10)
    ax2.grid(visible=False)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    savefig(fig, "model_comparison.png")


if __name__ == "__main__":
    main()
