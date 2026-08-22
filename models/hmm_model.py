"""
models/hmm_model.py

Gaussian HMM regime model (hmmlearn). See spec §6.2.

hmmlearn does not restart automatically the way sklearn's GaussianMixture
does with n_init, and EM (Baum-Welch) only ever finds a local optimum -- so
this wrapper runs several random-seeded restarts internally and keeps the
one with the highest training log-likelihood (spec §6.2, §11).

State indices coming out of `predict()` are ARBITRARY (spec §6.2, §11):
they carry no inherent "bull"/"bear" meaning and can permute between
refits. Always route through labeling/regime_labeler.py before treating
output as a named regime.
"""

from __future__ import annotations

import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM

from config import DEFAULT_CONFIG
from models.base import RegimeModel


class HMMRegimeModel(RegimeModel):
    def __init__(
        self,
        n_regimes: int = DEFAULT_CONFIG.n_regimes,
        covariance_type: str = DEFAULT_CONFIG.hmm_covariance_type,
        n_iter: int = DEFAULT_CONFIG.hmm_n_iter,
        n_restarts: int = DEFAULT_CONFIG.hmm_n_restarts,
        random_state: int | None = DEFAULT_CONFIG.seed,
    ):
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.n_restarts = n_restarts
        self.random_state = random_state

        self.model_: GaussianHMM | None = None
        self.best_log_likelihood_: float | None = None
        self.restart_log_likelihoods_: list[float] = []

    @property
    def probabilities_are_calibrated(self) -> bool:
        return True  # forward-backward posterior -- a genuine P(state_t | all data)

    def fit(self, X: np.ndarray) -> HMMRegimeModel:
        rng = np.random.RandomState(self.random_state)
        # Each restart gets its own seed DERIVED from the base seed, so the
        # whole fit is reproducible given `random_state` while still
        # actually exploring different EM initializations.
        restart_seeds = rng.randint(0, 2**31 - 1, size=self.n_restarts)

        best_model = None
        best_ll = -np.inf
        lls = []

        for seed in restart_seeds:
            candidate = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=int(seed),
            )
            with warnings.catch_warnings():
                # hmmlearn warns on non-convergence for some restarts; that's
                # expected and handled by best-of-restarts selection below --
                # don't let it spam the caller.
                warnings.simplefilter("ignore")
                candidate.fit(X)
                ll = candidate.score(X)

            lls.append(ll)
            if ll > best_ll:
                best_ll = ll
                best_model = candidate

        self.model_ = best_model
        self.best_log_likelihood_ = best_ll
        self.restart_log_likelihoods_ = lls
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        model = self._fitted_model()
        return model.predict(X)  # Viterbi -- single most likely path

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        model = self._fitted_model()
        return model.predict_proba(X)  # forward-backward posterior

    def score(self, X: np.ndarray) -> float:
        """Log-likelihood of X under the fitted model."""
        model = self._fitted_model()
        return model.score(X)

    def bic(self, X: np.ndarray) -> float:
        """
        Manual BIC (hmmlearn has no built-in .bic()), per spec §6.2:
            BIC = -2 * log_likelihood + n_params * log(n_samples)
        n_params counts free transition probabilities, means, and
        covariance parameters.
        """
        model = self._fitted_model()
        n_samples, n_features = X.shape
        k = self.n_regimes

        ll = model.score(X)

        n_trans = k * (k - 1)  # k rows of the transition matrix, each summing to 1
        n_start = k - 1  # initial-state distribution, sums to 1
        n_means = k * n_features

        if self.covariance_type == "full":
            n_cov = k * n_features * (n_features + 1) // 2
        elif self.covariance_type == "diag":
            n_cov = k * n_features
        elif self.covariance_type == "tied":
            n_cov = n_features * (n_features + 1) // 2
        elif self.covariance_type == "spherical":
            n_cov = k
        else:
            raise ValueError(f"Unrecognized covariance_type: {self.covariance_type}")

        n_params = n_trans + n_start + n_means + n_cov
        return -2 * ll + n_params * np.log(n_samples)

    def _fitted_model(self) -> GaussianHMM:
        """Returns self.model_, narrowed to non-None -- a type checker can't
        trace a bare `if self.model_ is None: raise` guard across the call
        boundary back into predict()/score()/etc, but it can trace a
        narrowed return type. Also just shorter at every call site than
        repeating `self.model_` after a separate validation call."""
        if self.model_ is None:
            raise RuntimeError("HMMRegimeModel.fit(X) must be called before predict/predict_proba/score/bic.")
        return self.model_
