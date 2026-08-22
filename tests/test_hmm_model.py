"""
tests/test_hmm_model.py

Phase 2 "done when" criteria (spec §12):
  - recovers the correct regime structure on synthetic 2-regime data
  - predict_proba rows sum to 1
  - multiple restarts correctly select the best log-likelihood run
"""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from models.hmm_model import HMMRegimeModel


def _make_synthetic_2regime_hmm_data(n_samples=600, seed=0):
    """
    Simulate from a KNOWN 2-state Gaussian HMM with a known, sticky
    transition matrix, per spec §10's testing strategy.
    """
    rng = np.random.RandomState(seed)
    means = np.array([[0.0, 0.0], [3.0, 3.0]])
    covs = [np.eye(2) * 0.5, np.eye(2) * 0.5]
    transmat = np.array([[0.97, 0.03], [0.03, 0.97]])

    states = np.zeros(n_samples, dtype=int)
    states[0] = rng.choice(2)
    for t in range(1, n_samples):
        states[t] = rng.choice(2, p=transmat[states[t - 1]])

    X = np.array([rng.multivariate_normal(means[s], covs[s]) for s in states])
    return X, states


def test_hmm_recovers_two_regimes():
    X, true_states = _make_synthetic_2regime_hmm_data()
    model = HMMRegimeModel(n_regimes=2, n_restarts=5, random_state=42).fit(X)
    pred_states = model.predict(X)

    # Label-numbering-invariant comparison -- state indices are arbitrary
    # (spec §6.2, §11), so we check clustering AGREEMENT, not exact match.
    ari = adjusted_rand_score(true_states, pred_states)
    assert ari > 0.8, f"Expected strong recovery of the known 2-regime structure, got ARI={ari:.3f}"


def test_predict_proba_rows_sum_to_one():
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=300, seed=1)
    model = HMMRegimeModel(n_regimes=2, n_restarts=3, random_state=1).fit(X)
    probs = model.predict_proba(X)

    assert probs.shape == (300, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-8)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_multiple_restarts_selects_best_log_likelihood():
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=300, seed=2)
    model = HMMRegimeModel(n_regimes=2, n_restarts=6, random_state=2).fit(X)

    assert len(model.restart_log_likelihoods_) == 6
    assert model.best_log_likelihood_ == max(model.restart_log_likelihoods_)
    assert model.model_.score(X) == pytest.approx(model.best_log_likelihood_)


def test_bic_is_finite():
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=300, seed=3)
    model = HMMRegimeModel(n_regimes=2, n_restarts=3, random_state=3).fit(X)
    bic = model.bic(X)
    assert np.isfinite(bic)


def test_score_matches_best_log_likelihood():
    """The public .score() wrapper was only ever exercised indirectly
    (bic() calls the fitted model's .score() internally too) -- added
    during a coverage-driven refinement pass to call it directly."""
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=200, seed=6)
    model = HMMRegimeModel(n_regimes=2, n_restarts=2, random_state=6).fit(X)
    assert model.score(X) == pytest.approx(model.best_log_likelihood_)


@pytest.mark.parametrize("covariance_type", ["full", "diag", "tied", "spherical"])
def test_bic_covariance_type_branches(covariance_type):
    """bic()'s n_cov calculation has a distinct formula per covariance_type
    (spec §6.2); only "full" (the default used everywhere else in this
    file) was ever exercised until this test -- added during a
    coverage-driven refinement pass."""
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=200, seed=4)
    model = HMMRegimeModel(n_regimes=2, covariance_type=covariance_type, n_restarts=2, random_state=4).fit(X)
    bic = model.bic(X)
    assert np.isfinite(bic)


def test_bic_rejects_unrecognized_covariance_type():
    X, _ = _make_synthetic_2regime_hmm_data(n_samples=100, seed=5)
    model = HMMRegimeModel(n_regimes=2, n_restarts=2, random_state=5).fit(X)
    model.covariance_type = "not_a_real_type"  # bypass hmmlearn's own validation to reach bic()'s branch directly
    with pytest.raises(ValueError, match="Unrecognized covariance_type"):
        model.bic(X)


def test_bic_prefers_true_regime_count_over_far_larger_k():
    """
    BIC's complexity penalty should favor the true 2-regime structure over
    a substantially over-parameterized fit on the same small synthetic
    dataset. Averaged over a few seeds to avoid one unlucky EM local optimum
    (a known source of flakiness in mixture-style likelihoods) failing the test.
    """
    wins = 0
    n_trials = 3
    for seed in range(n_trials):
        X, _ = _make_synthetic_2regime_hmm_data(n_samples=400, seed=100 + seed)
        model_2 = HMMRegimeModel(n_regimes=2, n_restarts=3, random_state=seed).fit(X)
        model_8 = HMMRegimeModel(n_regimes=8, n_restarts=3, random_state=seed).fit(X)
        if model_2.bic(X) < model_8.bic(X):
            wins += 1
    assert wins >= 2, f"Expected BIC to prefer n_regimes=2 over n_regimes=8 in most trials, won {wins}/{n_trials}"


def test_requires_fit_before_predict():
    model = HMMRegimeModel(n_regimes=2)
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((5, 2)))
