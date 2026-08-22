"""
examples/run_regime_detection_demo.py

End-to-end demonstration of the full pipeline (spec §13/§14):
load data -> features -> fit HMM/GMM/K-Means -> label -> BOCPD -> agreement.

Run with (from the project root):
    python examples/run_regime_detection_demo.py

If data/synthetic_broad_market.csv doesn't exist yet, run
examples/generate_synthetic_data.py first (this script will remind you).
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from data.features import compute_features
from data.loader import load_ohlcv
from evaluation.agreement import (
    changepoint_agreement,
    label_transition_points,
    pairwise_agreement,
)
from labeling.regime_labeler import label_regimes
from models.bayesian_changepoint import BOCPD
from models.gmm_model import GMMRegimeModel
from models.hmm_model import HMMRegimeModel
from models.kmeans_model import KMeansRegimeModel

DATA_PATH = _PROJECT_ROOT / "data" / "synthetic_broad_market.csv"
SEED = 42
N_REGIMES = 4


def main():
    if not DATA_PATH.exists():
        print(f"{DATA_PATH} not found -- generating synthetic demo data first...\n")
        from examples.generate_synthetic_data import main as generate_data

        generate_data()
        print()

    print(f"Loading OHLCV data from {DATA_PATH} ...")
    data = load_ohlcv(DATA_PATH)
    print(f"  {len(data)} bars, {data.index.min().date()} .. {data.index.max().date()}")

    train_end = data.index[int(len(data) * 0.6)]
    X, _scaler, feature_frame = compute_features(data, window_vol=20, train_end=str(train_end))
    timestamps = feature_frame.index
    returns = feature_frame["log_return"].values
    volatility = feature_frame["volatility"].values
    print(f"  {X.shape[0]} feature rows after warm-up drop, {X.shape[1]} features "
          f"(train period ends {train_end.date()})")

    print("\nFitting HMM (several restarts, keeping best log-likelihood)...")
    hmm = HMMRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)
    print(f"  best log-likelihood: {hmm.best_log_likelihood_:.2f} "
          f"(across {len(hmm.restart_log_likelihoods_)} restarts), BIC={hmm.bic(X):.2f}")

    print("Fitting GMM (n_init=10)...")
    gmm = GMMRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)
    print(f"  BIC={gmm.bic(X):.2f}, AIC={gmm.aic(X):.2f}")

    print("Fitting K-Means (n_init=10)...")
    kmeans = KMeansRegimeModel(n_regimes=N_REGIMES, random_state=SEED).fit(X)
    print(f"  inertia={kmeans.inertia():.2f}")

    print("\nLabeling regimes (shared labeler, spec §6.6)...")
    results = {
        "HMM": label_regimes(hmm, X, timestamps, returns, volatility, model_name="HMM"),
        "GMM": label_regimes(gmm, X, timestamps, returns, volatility, model_name="GMM"),
        "K-Means": label_regimes(kmeans, X, timestamps, returns, volatility, model_name="K-Means"),
    }
    for name, result in results.items():
        counts = pd.Series(result.labels).value_counts().to_dict()
        print(f"  {name:8s} state->label map: {result.state_to_label}")
        print(f"           label counts: {counts}")

    print("\nRunning Bayesian Online Change Point Detection...")
    bocpd = BOCPD(hazard_rate=1 / 250)
    bocpd_result = bocpd.run(returns)
    bocpd_changepoints = np.where(bocpd_result["changepoint_prob"] > 0.3)[0]
    print(f"  {len(bocpd_changepoints)} changepoints flagged (P > 0.3) out of {len(returns)} steps")

    print("\nCross-model agreement (spec §6.8)...")
    label_seqs = {name: r.labels for name, r in results.items()}
    agreement_df = pairwise_agreement(label_seqs)
    print(agreement_df.to_string(index=False))

    transitions = {name: label_transition_points(r.labels) for name, r in results.items()}
    cp_agreement_df = changepoint_agreement(bocpd_changepoints, transitions, tolerance=5)
    print("\nBOCPD vs. classification-model transitions:")
    print(cp_agreement_df.to_string(index=False))

    # Demo-only bonus: the synthetic generator embeds a ground-truth
    # "true_regime" column that data/loader.py never reads (it's not part
    # of standard OHLCV). Real market data has no such column -- this block
    # is purely a sanity check that the pipeline recovers a KNOWN answer.
    raw = pd.read_csv(DATA_PATH)
    if "true_regime" in raw.columns:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"])
        true_regime = raw.set_index("timestamp")["true_regime"].reindex(timestamps)
        print("\n[Demo-only] Detected vs. ground-truth regime accuracy "
              "(synthetic data has known true regimes; real data won't):")
        for name, result in results.items():
            acc = (pd.Series(result.labels, index=timestamps) == true_regime).mean()
            print(f"  {name:8s}: {acc:.1%} of bars match the synthetic ground-truth regime")

    print("\nDone. Launch the interactive dashboard with:")
    print("  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
