"""
tests/test_kmeans_model.py

Phase 3 "done when" criteria (spec §12): passes the same synthetic
recovery test as HMM/GMM; elbow/silhouette outputs are sane.
"""

import itertools

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, silhouette_score

from models.kmeans_model import KMeansRegimeModel


def _make_synthetic_2blob_data(n_samples=400, seed=0):
    rng = np.random.RandomState(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    X0 = rng.multivariate_normal([0, 0], np.eye(2) * 0.5, size=n0)
    X1 = rng.multivariate_normal([4, 4], np.eye(2) * 0.5, size=n1)
    X = np.vstack([X0, X1])
    true_labels = np.array([0] * n0 + [1] * n1)
    perm = rng.permutation(n_samples)
    return X[perm], true_labels[perm]


def test_kmeans_recovers_two_regimes():
    X, true_labels = _make_synthetic_2blob_data()
    model = KMeansRegimeModel(n_regimes=2, random_state=42).fit(X)
    pred_labels = model.predict(X)

    ari = adjusted_rand_score(true_labels, pred_labels)
    assert ari > 0.8, f"Expected strong recovery, got ARI={ari:.3f}"


def test_heuristic_probabilities_shape_and_normalization():
    X, _ = _make_synthetic_2blob_data(seed=1)
    model = KMeansRegimeModel(n_regimes=2, random_state=1).fit(X)
    probs = model.predict_proba(X)

    assert probs.shape == (len(X), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert model.probabilities_are_calibrated is False


def test_inertia_elbow_is_monotonically_non_increasing_in_k():
    X, _ = _make_synthetic_2blob_data(n_samples=300, seed=2)
    inertias = {}
    for k in (1, 2, 3, 8):
        model = KMeansRegimeModel(n_regimes=k, random_state=2).fit(X)
        inertias[k] = model.inertia()

    ks = sorted(inertias)
    for a, b in itertools.pairwise(ks):
        assert inertias[b] <= inertias[a] + 1e-6, "Inertia must never increase as k grows"


def test_silhouette_score_favors_true_k():
    X, _ = _make_synthetic_2blob_data(n_samples=300, seed=3)
    scores = {}
    for k in (2, 3, 4):
        model = KMeansRegimeModel(n_regimes=k, random_state=3).fit(X)
        labels = model.predict(X)
        scores[k] = silhouette_score(X, labels)

    # Two well-separated blobs -- silhouette should be highest at k=2 (the
    # true cluster count), the standard elbow/silhouette sanity check.
    assert scores[2] == max(scores.values())


def test_requires_fit_before_predict():
    model = KMeansRegimeModel(n_regimes=2)
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((5, 2)))
