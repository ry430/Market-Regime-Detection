# Market Regime Detection System

A Python system that detects and classifies market regimes — **bull, bear,
high-volatility, and sideways** — using four complementary techniques:
**Hidden Markov Models, Gaussian Mixture Models, K-Means clustering, and
Bayesian Online Change Point Detection (BOCPD)**. Results are presented in
an interactive Streamlit dashboard showing regime probabilities over time.

## Scope — read this first

**This is explicitly not:**
- A trading signal generator to use without further validation — regime
  labels are descriptive/exploratory, not a proven predictive edge.
- A claim that any one method is "the correct" classification — the four
  methods are different lenses on the same phenomenon, meant to be
  **compared**, not resolved into a single ground truth. They disagree with
  each other in this codebase's own demo output (see below), and that's
  the point, not a bug.
- Real-time/production-grade — a research and analysis tool over
  historical data, meant to be refit periodically, not a live streaming
  system.
- The only valid definition of "bull"/"bear"/etc. — the labeling rule
  (§ Labeling rule, below) is a reasonable default, not the sole correct one.

## Quickstart

```bash
cd regime_detection
pip install -r requirements.txt --break-system-packages   # or: pip install -r requirements.txt

# Generate synthetic demo data (see "About the demo data" below)
python examples/generate_synthetic_data.py

# Run the full pipeline end-to-end from the command line
python examples/run_regime_detection_demo.py

# Run the test suite
pytest tests/ -v

# Launch the interactive dashboard
streamlit run dashboard/app.py
```

## About the demo data

This project was built in a sandboxed environment with no network access to
a real market-data provider, so `examples/generate_synthetic_data.py`
generates synthetic OHLCV data with **known, embedded regime segments**
(`data/synthetic_*.csv` — deliberately named so they're never mistaken for
real tickers). `data/loader.py` is fully data-source-agnostic: point the
dashboard's "OHLCV CSV path" or `load_ohlcv()` at any real OHLCV CSV (same
5 columns: timestamp/date, open, high, low, close, volume) to analyze real
data — nothing elsewhere in the codebase assumes synthetic input.

The synthetic generator also writes a `true_regime` ground-truth column,
used only by `examples/run_regime_detection_demo.py` as a bonus sanity
check (`data/loader.py` never reads it — real data won't have it). On the
default dataset that check currently reports roughly:

| Model | Accuracy vs. synthetic ground truth |
|---|---|
| HMM | ~80% |
| GMM | ~70% |
| K-Means | ~45% |

This spread is itself informative, not a bug to chase to 100%: `bear` and
`high_volatility` recover cleanly across all three models (65–93%), while
`bull` vs. `sideways` is intrinsically the hardest distinction this
feature set can make — a single day's log return is mostly noise relative
to a modest drift edge, and the spec's feature set (§5/§6.1) uses raw daily
returns, not a smoothed momentum feature. K-Means lags HMM/GMM because it
minimizes Euclidean distance under an implicit equal-variance assumption,
which fits poorly when the high-volatility regime's spread is genuinely
much larger than the others' — a real, expected limitation of K-Means for
this kind of data, not a tuning miss (see § Known limitations).

## Architecture

```
regime_detection/
├── config.py                    # single source of truth for all defaults
├── conftest.py                  # pytest import path setup (see "Running the project")
├── data/
│   ├── loader.py                 # OHLCV ingestion (source-agnostic)
│   └── features.py               # returns, rolling volatility, skew, volume z-score
├── models/
│   ├── base.py                   # shared RegimeModel interface + RegimeResult
│   ├── hmm_model.py               # hmmlearn GaussianHMM wrapper (manual multi-restart)
│   ├── gmm_model.py               # sklearn GaussianMixture wrapper
│   ├── kmeans_model.py            # sklearn KMeans wrapper (+ heuristic soft probs)
│   └── bayesian_changepoint.py    # BOCPD, implemented directly (Adams & MacKay 2007)
├── labeling/
│   └── regime_labeler.py          # the ONE shared state/cluster -> regime-name mapper
├── evaluation/
│   ├── model_selection.py         # BIC/AIC, elbow, silhouette across candidate k
│   └── agreement.py               # cross-model ARI/NMI + BOCPD-vs-model timing checks
├── dashboard/
│   └── app.py                     # Streamlit app (see Quickstart)
├── tests/                         # see "Testing" below
├── examples/
│   ├── generate_synthetic_data.py
│   └── run_regime_detection_demo.py
├── requirements.txt
└── README.md
```

### Data flow

```mermaid
flowchart LR
    A[Historical OHLCV Data] --> B[Feature Engineering]
    B --> C[HMM - hmmlearn]
    B --> D[GMM - scikit-learn]
    B --> E[K-Means - scikit-learn]
    B --> F[Bayesian Change Point Detection]
    C --> G[Regime Labeling]
    D --> G
    E --> G
    G --> H[Cross-Model Agreement]
    F --> H
    G --> I[Interactive Dashboard]
    H --> I
```

## Running the project

Every entry point (`dashboard/app.py`, `examples/*.py`) inserts the project
root onto `sys.path` at the top of the file, and `conftest.py` does the same
for `pytest`. This means every module uses simple, flat, top-level-package
imports (`from data.loader import load_ohlcv`, `from models.hmm_model import
HMMRegimeModel`, etc.) rather than a `regime_detection.` namespace prefix,
and nothing needs an editable `pip install` to run. Run all commands from
inside this directory (the one containing this README).

## The four methods, briefly

- **HMM** (`hmmlearn.hmm.GaussianHMM`) — models regimes as a first-order
  Markov chain with Gaussian emissions. Explicitly temporal: today's regime
  probability depends on yesterday's, giving HMM output natural
  persistence — the probability curve should look "sticky," not flickering.
  hmmlearn doesn't restart automatically the way sklearn does, so
  `HMMRegimeModel` runs several random restarts internally and keeps the
  best log-likelihood.
- **GMM** (`sklearn.mixture.GaussianMixture`) — models the *unconditional*
  distribution as a mixture of Gaussians; no transition structure, so
  probabilities can flicker between adjacent time steps even when nothing
  really changed. That's an expected property difference from HMM, not a
  bug.
- **K-Means** (`sklearn.cluster.KMeans`) — hard clustering only, no native
  probabilities. `predict_proba()` derives a heuristic (softmax over
  negative distance-to-centroid) — **not** a calibrated probability the way
  GMM's or HMM's are. Every `RegimeModel` exposes
  `probabilities_are_calibrated` so callers can check this programmatically;
  the dashboard labels K-Means's probability chart accordingly.
- **BOCPD** — a different question from the other three: instead of
  classifying each time step into one of k persistent regime types, it asks
  *when* the data-generating distribution changed, via an online posterior
  over "steps since the last changepoint." No single dominant maintained
  PyPI package exists for this, so it's implemented directly here from
  Adams & MacKay (2007), using a Normal-Gamma conjugate prior and a
  constant hazard function. **Implementation note, because it's a subtle,
  easy-to-get-wrong point:** under a *constant* hazard, P(run length = 0 |
  data) is provably equal to the hazard rate at *every* time step,
  regardless of the data (it's a direct algebraic consequence of the
  recursion). Naively thresholding that quantity is therefore always-on or
  always-off. `BOCPD` instead reports P(run length ≤ a small window), which
  aggregates hypotheses whose *relative* posterior weight genuinely does
  depend on the data — see the extended note in
  `models/bayesian_changepoint.py`'s module docstring for the full
  derivation and a second, related fix (default prior scale).

## Labeling rule used (§6.6)

All three classification models funnel through **one shared function**
(`labeling/regime_labeler.py::build_state_to_label_map`) so labels are
comparable across methods — state/cluster indices are otherwise arbitrary
and can permute between refits. After fitting, each state/cluster's mean
return and mean volatility (in real, unstandardized units) are computed
from the data assigned to it, then classified:

1. Volatility above the `high_vol_percentile` (default: 75th) of **all**
   observations — regardless of return sign — → `high_volatility`.
2. Among what's left, the highest mean return → `bull`.
3. The lowest (most negative) mean return → `bear`.
4. Whatever remains → `sideways`.

This is a reasonable default, not the only valid rule — see § Scope.

## Configuration

All defaults live in `config.py` (`DEFAULT_CONFIG`) and are individually
overridable per call/constructor:

| Parameter | Module | Default | Description |
|---|---|---|---|
| `n_regimes` | models | 4 | Target regime count (validate via `evaluation/model_selection.py`) |
| `window_vol` | features | 20 | Bars in the rolling volatility window |
| `hmm_n_iter` | hmm_model | 1000 | Max EM iterations |
| `hmm_n_restarts` | hmm_model | 10 | Random restarts to avoid local optima |
| `hmm_covariance_type` | hmm_model | `"full"` | Emission covariance structure |
| `gmm_n_init` | gmm_model | 10 | sklearn-native restart count |
| `kmeans_n_init` | kmeans_model | 10 | sklearn-native restart count |
| `bocpd_hazard_rate` | bayesian_changepoint | 1/250 | Constant hazard → ~250-bar expected segment length |
| `high_vol_percentile` | regime_labeler | 75 | Volatility percentile threshold for `high_volatility` |
| `seed` | global | `None` | Reproducibility seed — set explicitly and log it with every run |

## Testing

```bash
pytest tests/ -v
```

36 tests, covering:
- **`test_features.py`** — known-value checks for returns/volatility, and
  an explicit no-lookahead-bias test (mutating future data must not change
  past feature values).
- **`test_hmm_model.py`**, **`test_gmm_model.py`**, **`test_kmeans_model.py`**
  — synthetic recovery tests against known ground truth (via
  `adjusted_rand_score`, since raw state indices are arbitrary), plus
  `predict_proba` shape/normalization and BIC/AIC/silhouette sanity checks.
- **`test_bayesian_changepoint.py`** — detected changepoints on a synthetic
  piecewise-constant series land within tolerance of the true ones; no
  majority of false positives on stationary noise; run-length posterior
  sums to 1 at every step.
- **`test_labeling.py`** — synthetic bull/bear/high-vol/sideways segments
  get the correct label across all three models via the one shared
  labeling function.

All tests use synthetic data with known ground truth (no network
dependency), per the spec's own testing strategy.

## Known limitations / pitfalls

Carried over from the design spec, plus two implementation-specific notes
found while building this:

- **State/cluster indices are arbitrary** and can permute between refits —
  always go through the shared labeler before comparing or displaying.
- **GMM/K-Means are scale-sensitive** — features are standardized (fit on
  the training period only) before fitting; skipping this lets whichever
  feature has the largest raw scale dominate the fit (verified empirically
  during development — see `tests/test_labeling.py`'s fixture, which
  standardizes for exactly this reason).
- **EM finds local optima** — HMM uses a manual multi-restart loop
  (hmmlearn has no `n_init`); GMM/K-Means use sklearn's native `n_init`.
- **GMM/K-Means flicker; HMM doesn't** — an expected property difference
  from HMM's temporal persistence, not a bug to smooth away.
- **K-Means "probabilities" are a heuristic**, not calibrated — flagged via
  `probabilities_are_calibrated` and labeled as such in the dashboard.
- **Lookahead bias from centered windows** — every rolling feature uses a
  trailing, right-aligned window only.
- **BOCPD's default Normal-Gamma prior must be scaled to the data.** A
  generically "uninformative" prior (e.g. an implied variance of order 1)
  is badly mismatched to return-scale data (variance ~1e-4) and silently
  defeats detection — the "long-established-run" hypothesis's posterior
  predictive stays falsely wide for a long time, so it comfortably
  "explains away" a genuine shift instead of being surprised by it.
  `BOCPD.run()` derives a data-scaled prior automatically
  (`NormalGammaParams.from_data`) whenever no explicit prior is passed.
- **BOCPD's raw P(run length = 0) is not a usable detection signal** under
  a constant hazard rate — it is provably equal to the hazard rate at every
  step regardless of the data. `changepoint_prob` instead aggregates
  P(run length ≤ a small window); see `models/bayesian_changepoint.py`.
- **K-Means's equal-variance assumption is a real limitation here**, not
  just a generic caveat — in this codebase's own demo, K-Means recovers the
  synthetic ground truth substantially less well than HMM/GMM specifically
  because the high-volatility regime's spread is much larger than the
  others', which Euclidean-distance clustering handles poorly.
- **Overfitting regime count to one period** — validate stability across
  different date ranges before treating a specific `n_regimes` as settled.

## Possible extensions (not implemented — out of scope for this build)

- `sklearn.mixture.BayesianGaussianMixture` (Dirichlet-process prior) to
  infer the effective component count instead of sweeping `n_components`
  via BIC.
- A rolling/smoothed momentum feature (e.g. N-day mean return) alongside
  raw daily log returns — would likely improve bull/sideways separation
  (see § About the demo data), at the cost of deviating from the spec's
  literal §5/§6.1 feature list.
- `ruptures`-based offline changepoint detection as an explicit cross-check
  against the online BOCPD output (the spec calls this out as a valuable
  complement; `ruptures` is in `requirements.txt` and ready to use, but no
  wrapper module is built here).
- A streaming/pruned BOCPD implementation for very long or high-frequency
  series (current implementation is O(T²) time/memory by design, adequate
  for the single-asset daily-bar research-tool scope in § Scope).

## References

- hmmlearn — https://hmmlearn.readthedocs.io
- scikit-learn — https://scikit-learn.org/stable
- ruptures — https://centre-borelli.github.io/ruptures-docs
- Streamlit — https://docs.streamlit.io
- Adams, R. P., & MacKay, D. J. C. (2007). "Bayesian Online Changepoint
  Detection." https://arxiv.org/abs/0710.3742
- hildensia/bayesian_changepoint_detection (reference implementation) —
  https://github.com/hildensia/bayesian_changepoint_detection
