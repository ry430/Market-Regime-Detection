"""
evaluation/model_selection.py

Model-selection diagnostics for choosing n_regimes / n_clusters (spec §6.7):
  - HMM: manual BIC (HMMRegimeModel.bic, spec §6.2) across a candidate range
  - GMM: sklearn-native .bic() / .aic() across a candidate range
  - K-Means: inertia elbow + silhouette_score across a candidate range

Report all three together; spec §6.7: "n_regimes=4 is a natural default...
but show the data-driven picture rather than assuming it." These functions
surface diagnostics -- they do NOT auto-pick a "best" k. That choice is
left to the user (or the dashboard's number-of-regimes control), informed
by this output.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from models.hmm_model import HMMRegimeModel
from models.gmm_model import GMMRegimeModel


def hmm_model_selection(
    X: np.ndarray, candidate_n_regimes: Iterable[int], random_state: Optional[int] = None, **hmm_kwargs
) -> pd.DataFrame:
    rows = []
    for k in candidate_n_regimes:
        model = HMMRegimeModel(n_regimes=k, random_state=random_state, **hmm_kwargs).fit(X)
        rows.append({"n_regimes": k, "log_likelihood": model.best_log_likelihood_, "bic": model.bic(X)})
    return pd.DataFrame(rows).set_index("n_regimes")


def gmm_model_selection(
    X: np.ndarray, candidate_n_regimes: Iterable[int], random_state: Optional[int] = None, **gmm_kwargs
) -> pd.DataFrame:
    rows = []
    for k in candidate_n_regimes:
        model = GMMRegimeModel(n_regimes=k, random_state=random_state, **gmm_kwargs).fit(X)
        rows.append({"n_regimes": k, "bic": model.bic(X), "aic": model.aic(X)})
    return pd.DataFrame(rows).set_index("n_regimes")


def kmeans_model_selection(
    X: np.ndarray, candidate_n_regimes: Iterable[int], random_state: Optional[int] = None, n_init: int = 10
) -> pd.DataFrame:
    rows = []
    for k in candidate_n_regimes:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)
        labels = model.labels_
        # silhouette_score is undefined for k=1 or when only one label is actually present.
        sil = silhouette_score(X, labels) if k >= 2 and len(set(labels)) > 1 else np.nan
        rows.append({"n_regimes": k, "inertia": model.inertia_, "silhouette": sil})
    return pd.DataFrame(rows).set_index("n_regimes")


def full_model_selection_report(
    X: np.ndarray, candidate_n_regimes: Iterable[int] = range(2, 7), random_state: Optional[int] = None
) -> dict:
    """Convenience wrapper: run all three selection diagnostics, keyed by model name."""
    candidate_n_regimes = list(candidate_n_regimes)
    return {
        "hmm": hmm_model_selection(X, candidate_n_regimes, random_state=random_state),
        "gmm": gmm_model_selection(X, candidate_n_regimes, random_state=random_state),
        "kmeans": kmeans_model_selection(X, candidate_n_regimes, random_state=random_state),
    }
