"""
models/gmm_model.py

Gaussian Mixture Model regime model (scikit-learn). See spec §6.3.

Unlike HMM, GMM treats each time step as i.i.d. -- there is no transition
structure, so its regime probabilities can (and will) flicker between
adjacent time steps in a way HMM's smoother, "sticky" posterior does not.
That's an expected property difference (spec §3), not a bug to smooth away.

sklearn's `n_init` already runs multiple EM restarts internally and keeps
the best log-likelihood, so (unlike HMM) no manual restart loop is needed.

Extension point (not implemented here, spec §6.3): `sklearn.mixture.
BayesianGaussianMixture` can infer the effective component count via a
Dirichlet-process prior instead of sweeping `n_components` via BIC --
worth trying once this basic pipeline works.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

from config import DEFAULT_CONFIG
from models.base import RegimeModel


class GMMRegimeModel(RegimeModel):
    def __init__(
        self,
        n_regimes: int = DEFAULT_CONFIG.n_regimes,
        covariance_type: str = DEFAULT_CONFIG.gmm_covariance_type,
        n_init: int = DEFAULT_CONFIG.gmm_n_init,
        random_state: int | None = DEFAULT_CONFIG.seed,
    ):
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state
        self.model_: GaussianMixture | None = None

    @property
    def probabilities_are_calibrated(self) -> bool:
        return True  # .predict_proba() gives genuine soft-clustering posteriors

    def fit(self, X: np.ndarray) -> GMMRegimeModel:
        self.model_ = GaussianMixture(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.model_.fit(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        model = self._fitted_model()
        return model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        model = self._fitted_model()
        return model.predict_proba(X)

    def bic(self, X: np.ndarray) -> float:
        model = self._fitted_model()
        return model.bic(X)

    def aic(self, X: np.ndarray) -> float:
        model = self._fitted_model()
        return model.aic(X)

    def _fitted_model(self) -> GaussianMixture:
        """See HMMRegimeModel._fitted_model's docstring for why this returns
        the narrowed model rather than just validating as a side effect."""
        if self.model_ is None:
            raise RuntimeError("GMMRegimeModel.fit(X) must be called before predict/predict_proba/bic/aic.")
        return self.model_
