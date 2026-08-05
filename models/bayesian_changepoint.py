"""
models/bayesian_changepoint.py

Bayesian Online Change Point Detection (BOCPD), Adams & MacKay (2007):
https://arxiv.org/abs/0710.3742

Unlike HMM/GMM/K-Means, BOCPD does not classify each time step into one of
k persistent regime "types" -- it asks a narrower, complementary question:
*when* did the data-generating distribution change? It maintains an online
posterior over "run length" r_t (steps since the last changepoint).

There is no single dominant maintained PyPI package for this (spec §6.5);
this is a direct implementation of the core recursion, using a Normal-Gamma
conjugate prior (unknown mean AND variance -- appropriate for return-like
data) and a constant hazard function, structured after the commonly-cited
open reference implementation:
https://github.com/hildensia/bayesian_changepoint_detection

For an offline / classical cross-check against this online Bayesian
output, see evaluation code built on `ruptures` (spec §6.5).

Two implementation notes worth being explicit about, since both are easy
to get subtly wrong (and both did, in fact, need fixing during development
-- see the module's test suite):

1. PRIOR SCALE MATTERS. The Normal-Gamma prior's implied variance must be
   in the ballpark of the data's actual scale. Log returns have variance on
   the order of 1e-4 (roughly (1%)^2) -- a generic "uninformative" prior
   (e.g. beta0=1, implying an expected variance of order 1) is catastrophically
   mismatched: it makes the "long, established run" hypothesis's posterior
   predictive falsely WIDE for dozens/hundreds of steps (the fixed prior
   pseudo-count dominates the tiny per-step variance contributions), so it
   ends up comfortably "explaining away" a genuine regime shift instead of
   being surprised by it -- silently defeating detection. `BOCPD.run()`
   therefore derives a data-scaled prior automatically via
   `NormalGammaParams.from_data()` whenever no explicit `prior` is passed.

2. P(r_t = 0 | x_1:t) IS MATHEMATICALLY EQUAL TO THE HAZARD RATE AT EVERY
   STEP, REGARDLESS OF THE DATA, whenever the hazard is constant. This
   follows directly from the recursion: the normalizing constant
   Z = sum_r P(r_{t-1}, x_1:t-1) * pi_t^(r_{t-1}) is identical whether you
   split it by (1-H) [growth] or H [changepoint] weights, so
   P(r_t=0, x_1:t) / Z = H * Z / Z = H exactly. So P(r_t=0) alone carries
   NO information and must not be used as a detection signal (thresholding
   it is either always-on or always-off). The informative, data-dependent
   quantity is how probability mass is distributed among SMALL positive
   run lengths right after a real change -- so `changepoint_prob` here is
   P(r_t <= recent_window | x_1:t), which aggregates r=1..window (whose
   RELATIVE posterior weight genuinely does depend on how well each
   hypothesis fits the incoming data) alongside r=0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import gammaln

from config import DEFAULT_CONFIG


@dataclass
class NormalGammaParams:
    """
    Normal-Gamma conjugate prior/posterior for a Gaussian with unknown mean
    and precision: mu | lambda ~ Normal(mu0, 1 / (kappa * lambda)),
    lambda ~ Gamma(alpha, beta). The standard conjugate choice for
    "return-like" data with unknown mean AND unknown variance (spec §6.5).

    Defaults imply E[variance] = beta0 / (alpha0 - 1) = 1e-4, i.e.
    E[std] = 1% -- a reasonable center for DAILY equity-like log returns.
    For data at a different scale (a different asset class, bar frequency,
    or a non-return series), prefer `NormalGammaParams.from_data(x)` over
    these literal defaults -- and note `BOCPD.run()` already does this
    automatically whenever no `prior` is passed in explicitly.
    """

    mu0: float = 0.0
    kappa0: float = 1.0
    alpha0: float = 2.0
    beta0: float = 1e-4

    @classmethod
    def from_data(cls, x: np.ndarray, kappa0: float = 1.0, alpha0: float = 2.0) -> "NormalGammaParams":
        """
        Build a weakly-informative prior SCALED to the data at hand via a
        quick empirical-Bayes variance estimate (a simple, standard fix for
        the prior-mismatch failure mode described in this module's
        docstring). `alpha0` must be > 1 for a finite prior variance mean.
        """
        x = np.asarray(x, dtype=float)
        empirical_var = float(np.var(x)) if len(x) > 1 else 1e-4
        empirical_var = max(empirical_var, 1e-12)  # guard against a degenerate all-equal input
        beta0 = empirical_var * (alpha0 - 1)  # solves E[variance] = beta0/(alpha0-1) = empirical_var
        return cls(mu0=float(np.mean(x)), kappa0=kappa0, alpha0=alpha0, beta0=beta0)


def _student_t_pdf(x: float, df: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Vectorized Student's-t PDF. `df`, `loc`, `scale` are arrays, one entry
    per currently-tracked run-length hypothesis; `x` is the scalar new
    observation broadcast against them.
    """
    scale = np.clip(scale, 1e-12, None)  # guard against numerical underflow
    z = (x - loc) / scale
    log_norm = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi) - np.log(scale)
    log_kernel = -((df + 1) / 2) * np.log1p(z**2 / df)
    return np.exp(log_norm + log_kernel)


class BOCPD:
    """
    Online Bayesian change point detection with a Normal-Gamma conjugate
    prior and a constant hazard function.

    A constant hazard `hazard_rate` implies a geometric prior on segment
    length with expected length `1 / hazard_rate` (spec §6.5, config
    `bocpd_hazard_rate`).
    """

    def __init__(
        self,
        hazard_rate: float = DEFAULT_CONFIG.bocpd_hazard_rate,
        prior: Optional[NormalGammaParams] = None,
        recent_window: int = 3,
    ):
        if not (0 < hazard_rate < 1):
            raise ValueError("hazard_rate must be in (0, 1).")
        if recent_window < 0:
            raise ValueError("recent_window must be >= 0.")
        self.hazard_rate = hazard_rate
        # None -> auto-derive a data-scaled prior inside run() via
        # NormalGammaParams.from_data(); see module docstring note 1.
        self.prior = prior
        # See module docstring note 2 for why changepoint_prob aggregates
        # P(r_t <= recent_window) rather than using P(r_t=0) alone.
        self.recent_window = recent_window

    def run(self, x: np.ndarray) -> dict:
        """
        Run BOCPD over a 1D observation sequence (e.g. log returns).

        Returns a dict with:
          - "run_length_posterior": (T+1, T+1) lower-triangular matrix,
            R[t, r] = P(run length r at "time" t | x_1..t). Row 0 is the
            distribution before any observation.
          - "changepoint_prob": (T,) array, changepoint_prob[t] =
            P(r_t <= recent_window | x_1..t) -- the probability that the
            current run started very recently. See module docstring note 2
            for why this (not raw P(r_t=0)) is the informative quantity.
          - "map_run_length": (T,) array, argmax_r R[t+1, r] at each step --
            a point estimate of "how long since the last changepoint";
            plotting this shows the classic BOCPD "sawtooth" (grows ~1/step,
            resets sharply at real changepoints).
          - "prior": the NormalGammaParams actually used (useful when it
            was auto-derived from the data).
        """
        x = np.asarray(x, dtype=float)
        T = len(x)
        if T == 0:
            raise ValueError("BOCPD.run() requires at least one observation.")

        prior = self.prior if self.prior is not None else NormalGammaParams.from_data(x)
        H = self.hazard_rate

        # R[t, r] = P(run length = r | x_1..t), stored densely for clarity
        # (O(T^2) memory/time) -- appropriate at the scale this system
        # targets (single-asset daily bars, a "research tool", spec §1).
        # A streaming/pruned version would be needed for very long,
        # high-frequency series.
        R = np.zeros((T + 1, T + 1))
        R[0, 0] = 1.0

        # Sufficient statistics of the Normal-Gamma posterior for each
        # currently-tracked run-length hypothesis, indexed the same way as
        # R's columns. Index 0 always represents "a changepoint just
        # happened here", i.e. the prior.
        mu = np.array([prior.mu0])
        kappa = np.array([prior.kappa0])
        alpha = np.array([prior.alpha0])
        beta = np.array([prior.beta0])

        changepoint_prob = np.zeros(T)
        map_run_length = np.zeros(T, dtype=int)

        for t in range(T):
            xt = x[t]

            df = 2 * alpha
            loc = mu
            scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
            pred_probs = _student_t_pdf(xt, df, loc, scale)

            growth_probs = R[t, : t + 1] * pred_probs * (1 - H)
            cp_prob = np.sum(R[t, : t + 1] * pred_probs * H)

            new_probs = np.zeros(t + 2)
            new_probs[0] = cp_prob
            new_probs[1:] = growth_probs

            total = new_probs.sum()
            if total <= 0 or not np.isfinite(total):
                # Numerical underflow guard: fall back to uniform rather
                # than propagate NaNs -- unlikely with a data-scaled prior,
                # but cheap to guard against.
                new_probs = np.full(t + 2, 1.0 / (t + 2))
            else:
                new_probs /= total
            R[t + 1, : t + 2] = new_probs

            changepoint_prob[t] = new_probs[: min(self.recent_window + 1, t + 2)].sum()
            map_run_length[t] = int(np.argmax(new_probs))

            new_mu = np.empty(t + 2)
            new_kappa = np.empty(t + 2)
            new_alpha = np.empty(t + 2)
            new_beta = np.empty(t + 2)

            new_mu[0] = prior.mu0
            new_kappa[0] = prior.kappa0
            new_alpha[0] = prior.alpha0
            new_beta[0] = prior.beta0

            new_kappa[1:] = kappa + 1
            new_mu[1:] = (kappa * mu + xt) / (kappa + 1)
            new_alpha[1:] = alpha + 0.5
            new_beta[1:] = beta + (kappa * (xt - mu) ** 2) / (2 * (kappa + 1))

            mu, kappa, alpha, beta = new_mu, new_kappa, new_alpha, new_beta

        return {
            "run_length_posterior": R,
            "changepoint_prob": changepoint_prob,
            "map_run_length": map_run_length,
            "prior": prior,
        }

    def detect_changepoints(self, x: np.ndarray, threshold: float = 0.3) -> np.ndarray:
        """
        Convenience wrapper: run BOCPD and return integer time indices where
        `changepoint_prob` exceeds `threshold`. `threshold` is a
        detection-sensitivity display/decision knob, not part of the model
        itself -- lower it to catch more, smaller shifts at the cost of
        more false positives.
        """
        result = self.run(x)
        return np.where(result["changepoint_prob"] > threshold)[0]
