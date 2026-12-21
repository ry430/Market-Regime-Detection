<div align="center">

<img src="docs/brand/banner.png" alt="Market Regime Detection — procedural illustration of a price path crossing four muted regime-colored zones" width="100%">

<sub>Cover illustration, not a data figure — procedurally generated, not AI raster art (no text-to-image tool was available to produce it); see [`docs/visual_asset_prompts.md`](docs/visual_asset_prompts.md) and [`docs/generate_brand_assets.py`](docs/generate_brand_assets.py).</sub>

---

# Market Regime Detection

**Four statistical lenses on the same market history — Hidden Markov Models, Gaussian Mixture Models, K-Means, and Bayesian Online Change Point Detection — compared honestly, not averaged into one answer.**

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![hmmlearn](https://img.shields.io/badge/hmmlearn-0.3-444444)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)
![tests](https://img.shields.io/badge/tests-80%20passing-2E7D46)

</div>

<br>

![Price chart shaded by HMM-detected regime, with BOCPD changepoints marked](docs/images/hero_price_regimes.png)

<sub>Synthetic demo data (see [About the demo data](#about-the-demo-data)) — background shading is the HMM's regime call at each day, dotted lines are BOCPD-flagged changepoints. Every chart in this README is generated straight from this codebase; regenerate them anytime with `python docs/generate_readme_visuals.py`.</sub>

## Contents

- [Scope — read this first](#scope--read-this-first)
- [Quickstart](#quickstart)
- [Results at a glance](#results-at-a-glance)
- [The four methods](#the-four-methods)
- [Architecture](#architecture)
- [Labeling rule](#labeling-rule-used-66)
- [Configuration](#configuration)
- [Testing](#testing)
- [Deployment](#deployment)
- [Known limitations](#known-limitations--pitfalls)
- [Possible extensions](#possible-extensions)
- [References](#references)

## Scope — read this first

**This is explicitly not:**
- A trading signal generator to use without further validation — regime labels are descriptive/exploratory, not a proven predictive edge.
- A claim that any one method is "the correct" classification — the four methods are different lenses on the same phenomenon, meant to be **compared**, not resolved into a single ground truth. They disagree with each other in this codebase's own demo output below, and that's the point, not a bug.
- Real-time/production-grade — a research and analysis tool over historical data, meant to be refit periodically, not a live streaming system.
- The only valid definition of "bull"/"bear"/etc. — the [labeling rule](#labeling-rule-used-66) is a reasonable default, not the sole correct one.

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

### About the demo data

This project was built in a sandboxed environment with no network access to a real market-data provider, so `examples/generate_synthetic_data.py` generates synthetic OHLCV data with **known, embedded regime segments** (`data/synthetic_*.csv` — deliberately named so they're never mistaken for real tickers). `data/loader.py` is fully data-source-agnostic: point the dashboard's "OHLCV CSV path" or `load_ohlcv()` at any real OHLCV CSV (same 5 columns: timestamp/date, open, high, low, close, volume) to analyze real data — nothing elsewhere in the codebase assumes synthetic input.

The synthetic generator also writes a `true_regime` ground-truth column, used only by `examples/run_regime_detection_demo.py` and `docs/generate_readme_visuals.py` as a bonus sanity check (`data/loader.py` never reads it — real data won't have it).

### Analyze your own OHLCV CSV

Use the CSV runner to fit HMM, GMM, and K-Means models and create a self-contained HTML report with interactive charts, per-bar states/probabilities, model summaries, and pairwise agreement CSVs:

```bash
python examples/analyze_ohlcv_csv.py --input path/to/ohlcv.csv
```

The runner accepts either a single timestamp column (`timestamp`, `datetime`, or `date`) or separate `Date` and `Time` columns, plus `open`, `high`, `low`, `close`, and `volume` (case-insensitive). Extra columns are ignored. For a large minute-bar file, choose a reproducible random block of consecutive source dates to keep memory use and run time bounded:

```bash
python examples/analyze_ohlcv_csv.py \
  --input path/to/NQ.csv \
  --sample-days 4 \
  --seed 20261221 \
  --output-dir outputs/nq_1m_report
```

With `--sample-days`, the CSV is scanned in chunks and only the selected dates are loaded. The HTML report and CSV artifacts are written to `--output-dir` (default: `outputs/csv_analysis/`). Serve that directory with any static file server or open `index.html` directly; Plotly is embedded, so the charts do not need a network connection. The default rolling feature window is 20 bars; volatility is not annualized when the median bar spacing is intraday. Models use 4 regimes by default, a fixed seed, up to 300 HMM EM iterations, and 3 HMM restarts to keep ad-hoc runs bounded.

The report is descriptive, not a held-out forecast test or trading signal. For short samples, regime assignments can be unstable; HMM posteriors are smoothed over the analyzed sequence and are not causal live probabilities. Do not commit proprietary or licensed market data to the repository; the runner reads it from a local path.

## Results at a glance

Three classifiers, fit on the **same** feature matrix, the **same** day. They don't converge on the same picture:

![HMM, GMM, and K-Means regime calls on the same price series, stacked for comparison](docs/images/cross_model_comparison.png)

HMM's blocks are clean because it has a transition structure biasing it toward staying put; GMM is noisier because it doesn't; K-Means is noisiest of all because it clusters on Euclidean distance under an implicit equal-variance assumption that fits this data poorly (see [Known limitations](#known-limitations--pitfalls)). Quantified against each other and against the synthetic ground truth:

![Bar chart of accuracy vs. synthetic ground truth, and a heatmap of pairwise Adjusted Rand Index between models](docs/images/model_comparison.png)

| | vs. ground truth | reads as |
|---|---|---|
| **HMM** | ~82% | Best overall — temporal persistence resolves ambiguous single days by borrowing context from neighbors. |
| **GMM** | ~70% | Genuine soft-clustering posteriors, but no memory — more label churn than HMM by construction. |
| **K-Means** | ~46% | Hard clusters only; struggles most where volatility genuinely differs a lot across regimes. |

`bear` and `high_volatility` recover cleanly across all three models (65–93% each); `bull` vs. `sideways` is the hardest distinction the *default* feature set can make — a single day's log return is mostly noise relative to a modest drift edge, and the spec's own feature set (§5/§6.1) uses raw daily returns, not a smoothed momentum signal. That's a property of the problem, not a bug — and it's addressable: an opt-in momentum feature measurably fixes most of it for HMM and GMM (not for K-Means) without changing the spec-compliant default. See [Possible extensions](#possible-extensions).

## The four methods

<table>
<tr>
<td width="50%" valign="top">

**Hidden Markov Model** — `hmmlearn.hmm.GaussianHMM`

Models regimes as a first-order Markov chain with Gaussian emissions. Explicitly temporal: today's regime probability depends on yesterday's, giving output natural persistence. hmmlearn doesn't restart automatically the way sklearn does, so `HMMRegimeModel` runs several random restarts internally and keeps the best log-likelihood.

**Gaussian Mixture Model** — `sklearn.mixture.GaussianMixture`

Models the *unconditional* distribution as a mixture of Gaussians — no transition structure, so probabilities can flicker between adjacent days even when nothing really changed. Expected property difference from HMM, not a bug.

</td>
<td width="50%" valign="top">

![HMM's stacked regime probability is sticky and confident; GMM's flickers day to day](docs/images/probability_persistence.png)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**K-Means** — `sklearn.cluster.KMeans`

Hard clustering only, no native probabilities. `predict_proba()` derives a heuristic (softmax over negative distance-to-centroid) — **not** a calibrated probability the way GMM's or HMM's are. Every `RegimeModel` exposes `probabilities_are_calibrated` so callers can check this programmatically.

**Bayesian Online Change Point Detection**

A different question from the other three: instead of classifying each day into one of *k* persistent types, it asks *when* the data-generating distribution changed. No dominant maintained PyPI package exists for this, so it's implemented directly from Adams & MacKay (2007).

</td>
<td width="50%" valign="top">

![BOCPD run-length sawtooth plot and changepoint probability signal](docs/images/bocpd_mechanism.png)

</td>
</tr>
</table>

> **Important — a subtle, easy-to-get-wrong point, documented here because it cost real debugging time:** under a *constant* hazard rate, P(run length = 0 | data) is provably equal to the hazard rate at **every** time step, regardless of the data — a direct algebraic consequence of the recursion (growth and changepoint terms share the same normalizer). Naively thresholding that quantity is therefore always-on or always-off. `BOCPD` instead reports P(run length ≤ a small window), which aggregates hypotheses whose *relative* posterior weight genuinely does depend on the data. Full derivation, plus a second related fix (the default prior must be scaled to the data — a generic "uninformative" prior silently defeats detection), is in `models/bayesian_changepoint.py`'s module docstring.

## Architecture

```
regime_detection/
├── config.py                    # single source of truth for all defaults
├── conftest.py                  # pytest import path setup (see "Running the project")
├── data/
│   ├── loader.py                 # OHLCV ingestion (source-agnostic)
│   └── features.py               # returns, rolling volatility, skew, volume z-score, opt-in momentum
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
│   └── app.py                     # Streamlit app (see Quickstart); auto-generates demo data if missing
├── docs/
│   ├── generate_readme_visuals.py     # regenerates every core chart in this README from live fits
│   ├── evaluate_momentum_extension.py # measures the opt-in momentum feature (see Possible extensions)
│   ├── momentum_extension_results.md  # ^ output of the above
│   ├── visual_asset_prompts.md        # image-gen prompts for the banner/icon (for external AI tools)
│   ├── generate_brand_assets.py       # builds the banner/icon as procedural vector art instead
│   ├── screenshot_site.py             # renders site/ to docs/images/site_preview.png (needs wkhtmltoimage)
│   ├── brand/                         # ^ generate_brand_assets.py's output (banner.png/svg, icon.png/svg)
│   └── images/
├── tests/                         # see Testing
├── examples/
│   ├── generate_synthetic_data.py
│   ├── run_regime_detection_demo.py
│   └── analyze_ohlcv_csv.py       # fit models and generate a standalone report from a local CSV
├── site/                        # static results showcase for Vercel (see Deployment § Vercel)
│   ├── index.html                # self-contained, no build step, no JS framework
│   ├── styles.css
│   ├── images/                   # copies of the charts above, not symlinks (see site/README.md)
│   └── README.md                 # Vercel deploy steps + pre-deploy checklist
├── .streamlit/config.toml       # theme + production server settings (see Deployment)
├── Dockerfile                   # see Deployment
├── docker-compose.yml           # ^
├── Procfile                     # ^ (Heroku-style buildpack platforms)
├── .dockerignore
├── .gitignore                   # see its own comment re: why generated charts/data ARE tracked
├── .github/workflows/ci.yml     # tests + demo script + dashboard smoke test + Docker build, on every push
├── pyproject.toml               # project metadata; `pip install -e .` support (see Deployment)
├── requirements.txt
└── README.md
```

<details>
<summary><strong>Data flow diagram</strong></summary>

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
</details>

<details>
<summary><strong>Running the project — import path notes</strong></summary>
<br>

Every entry point (`dashboard/app.py`, `examples/*.py`, `docs/generate_readme_visuals.py`) inserts the project root onto `sys.path` at the top of the file, and `conftest.py` does the same for `pytest`. This means every module uses simple, flat, top-level-package imports (`from data.loader import load_ohlcv`, `from models.hmm_model import HMMRegimeModel`, etc.) rather than a `regime_detection.` namespace prefix, and nothing needs an editable `pip install` to run. Run all commands from inside this directory (the one containing this README).
</details>

## Labeling rule used (§6.6)

All three classification models funnel through **one shared function** (`labeling/regime_labeler.py::build_state_to_label_map`) so labels are comparable across methods — state/cluster indices are otherwise arbitrary and can permute between refits. After fitting, each state/cluster's mean return and mean volatility (in real, unstandardized units) are computed from the data assigned to it, then classified:

1. Volatility above the `high_vol_percentile` (default: 75th) of **all** observations — regardless of return sign — → `high_volatility`.
2. Among what's left, the highest mean return → `bull`.
3. The lowest (most negative) mean return → `bear`.
4. Whatever remains → `sideways`.

This is a reasonable default, not the only valid rule — see [Scope](#scope--read-this-first). Visually, here's what that 2D rule is working with:

<p align="center"><img src="docs/images/feature_space.png" width="640" alt="Scatter plot of return vs. volatility, colored by labeled regime"></p>

`high_volatility` (top, amber) separates from everything else almost by inspection. `bull` (green) and `sideways` (gray) overlap heavily near the origin — the same weak-signal problem visible in [Results at a glance](#results-at-a-glance), now visible spatially.

## Configuration

All defaults live in `config.py` (`DEFAULT_CONFIG`) and are individually overridable per call/constructor:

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

**80 tests · 9 files · 99% coverage on the core library · 0 lint/type issues · 0 known dependency vulnerabilities.** All synthetic data with known ground truth — no network dependency, per the spec's own testing strategy.

| File | Covers |
|---|---|
| `test_features.py` | Known-value checks for returns/volatility; an explicit no-lookahead-bias test (mutating future data must not change past values); the opt-in momentum feature (off by default, correct when enabled). |
| `test_hmm_model.py`, `test_gmm_model.py`, `test_kmeans_model.py` | Synthetic recovery against known ground truth (`adjusted_rand_score`, since raw state indices are arbitrary); `predict_proba` shape/normalization; BIC/AIC/silhouette sanity checks across every covariance-type branch, not just the default. |
| `test_bayesian_changepoint.py` | Detected changepoints land within tolerance on a synthetic piecewise-constant series; no majority of false positives on stationary noise; run-length posterior sums to 1 at every step; a mocked-underflow test confirming the numerical fallback guard produces a valid distribution, not just a comment claiming it would. |
| `test_labeling.py` | Synthetic bull/bear/high-vol/sideways segments get the correct label across all three models via the one shared labeling function. |
| `test_loader.py`, `test_evaluation.py`, `test_base.py` | Added during a coverage-driven refinement pass, once `pytest-cov` made the gaps concrete: `data/loader.py` sat at 23% (every other test builds a DataFrame in memory, never touching the real CSV-reading/validation path) and `evaluation/*.py` sat at 0% (not in the spec's originally-listed 6 test files, §4/§10 — defensible until there was a number making the gap visible instead of theoretical). |

The only uncovered lines in the core library are four `raise NotImplementedError` statements inside `RegimeModel`'s abstract methods — Python's ABC machinery makes them permanently uncallable (every concrete subclass overrides them; the class can't be instantiated directly), not a real gap.

**Static analysis**, run manually during development and enforced in CI: `ruff check .`, `mypy`, `pip-audit -r requirements.txt` — all dev-only tooling (`pip install -e ".[dev]"`), none of it a runtime dependency of the app.

> **A config change that looked safe and wasn't, caught by testing the install rather than trusting the intent behind it:** `pyproject.toml`'s `[tool.mypy]` originally pinned `python_version = "3.10"` to match `requires-python`. That made mypy fail on numpy's *own* stub file, not this project's code, once pip resolved numpy 2.5.2 — numpy's stubs had started using Python 3.12+ syntax internally. The fix was to drop the pin, not cap numpy's version to dodge it (holding back a real dependency to satisfy a type-checker's parsing quirk would have been the wrong trade). mypy now defaults to the interpreter's own version; real cross-version compatibility is CI's `test` job's job, running actual code across 3.10–3.12, not mypy's static analysis of it.

## Deployment

Two genuinely different artifacts deploy to two genuinely different places — worth seeing as a map before the details:

```mermaid
flowchart LR
    Core["Core library<br/>data · models · labeling · evaluation"]
    Core -->|imported live, every request| Dash["Interactive dashboard<br/>dashboard/app.py"]
    Core -->|imported live, every request| Lib["pip install -e .<br/>(as a library)"]
    Core -.->|charts generated once,<br/>checked into git as static files| Static["Static showcase<br/>site/"]

    Dash --> Docker["Docker / Compose"]
    Dash --> Cloud["Streamlit Community Cloud"]
    Dash --> PaaS["Render · Railway · Procfile"]
    Static --> Vercel["Vercel"]
```

The dashed arrow is doing real work, not just decoration: `site/` never imports Python at request time, which is *why* it can run on Vercel while the dashboard can't (see § Vercel below). Jump to: [Docker](#docker) · [Streamlit Community Cloud](#streamlit-community-cloud) · [Other platforms](#other-platforms-render-railway-flyio-heroku-style-buildpacks-cloud-run-ecs-) · [Vercel](#vercel) · [CI](#ci) · [Using this as a library](#using-this-as-a-library-instead-of-deploying-the-dashboard).

### Docker

```bash
docker build -t market-regime-detection .
docker run -p 8501:8501 market-regime-detection
```

Or with Compose (also mounts `data/` as a volume, so demo data generated on first run — or real OHLCV CSVs you drop in — persist across restarts):

```bash
docker compose up --build
```

Open `http://localhost:8501`. The image is `python:3.12-slim` — every dependency (including `hmmlearn`) ships a manylinux wheel for it, verified during development (`pip download` pulled `.whl` for all of them, nothing needed compiling), so no build toolchain is baked into the image.

**Honest gap:** Docker itself isn't available in the sandboxed environment this was built in, so the Dockerfile's individual pieces were validated directly rather than end-to-end — the exact `pip install` (wheel availability, above), the exact health-check request (`/_stcore/health` → `200 ok`, confirmed by actually starting the Streamlit server and curling it), and the dashboard's behavior when demo data is missing (below). What's *not* independently verified is `docker build` itself succeeding. Run it once after pulling this down; if anything's off, it's most likely a base-image or layer-caching detail, not the underlying app logic.

### Streamlit Community Cloud

No Dockerfile needed — Streamlit Cloud just needs a GitHub repo, `requirements.txt`, and an entry-point path:

1. Push this repo to GitHub (the demo CSVs and README charts are intentionally committed, not gitignored — see `.gitignore`'s comment — so nothing extra needs to happen at deploy time).
2. [share.streamlit.io](https://share.streamlit.io) → New app → point at this repo, branch, and `dashboard/app.py`.
3. Deploy. `.streamlit/config.toml`'s theme and settings apply automatically.

### Other platforms (Render, Railway, Fly.io, Heroku-style buildpacks, Cloud Run, ECS, ...)

Two files cover most of these without platform-specific config:
- **`Procfile`** — for buildpack-based platforms that look for one (Heroku, some Railway setups).
- **`Dockerfile`** — for anything that deploys directly from a container (Render, Fly.io, Cloud Run, ECS, plain Railway).

Both respect `$PORT` if the platform injects one (Render/Railway/Cloud Run convention) and fall back to Streamlit's default (8501) otherwise — no platform-specific edits should be needed.

### Vercel

**Not for the interactive dashboard** — Vercel's deployment model is serverless functions (stateless, ephemeral, short execution windows) and static hosting; Streamlit needs a persistent server process with WebSocket support for its reactivity (`st.session_state`, live re-runs on interaction). This is a real architectural mismatch, not a missing config file — confirmed against the Streamlit community's own guidance while building this (their forum's own wording: Vercel "cannot serve Streamlit apps"), not assumed. A `vercel.json` that pretends otherwise would deploy something that looks fine until the first interaction breaks it.

What Vercel *is* genuinely a good fit for: `site/` is a static, zero-build results showcase — the same charts as this README, real output, no server-side Python at request time. Root Directory = `site`, framework preset "Other," deploy. Full instructions and a pre-deploy checklist are in `site/README.md`. It links back to this section for the actual interactive tool rather than trying to replace it.

<p align="center"><img src="docs/images/site_preview.png" width="640" alt="Screenshot of the static site/ showcase: header, banner, and the same static-vs-interactive disclosure this section makes in prose"></p>

<sub>Screenshot, not a mockup — `docs/screenshot_site.py` renders the actual checked-in `site/index.html`. Requires `wkhtmltoimage` (a system binary, not a pip package) locally if you want to regenerate it; not part of any deploy path.</sub>

### What happens with zero manual setup

`dashboard/app.py` checks for demo data on every load and generates it on the spot if none is found (`_ensure_demo_data`), falling back to a temp directory if the app's own folder turns out to be read-only (some PaaS filesystems mount the app read-only) — tested directly by mocking a filesystem write failure, not just by inspection. A completely fresh deploy — no pre-generated CSVs, no manual `python examples/generate_synthetic_data.py` step — still renders a working dashboard on first load, at the cost of a few extra seconds the first time.

### CI

`.github/workflows/ci.yml` runs three jobs on every push and PR: **lint** (`ruff`, `mypy`, `pip-audit`), **test** (the suite with coverage across Python 3.10–3.12, the end-to-end demo script, a dashboard smoke test via `streamlit.testing.v1.AppTest`), and **docker** (build the image, confirm the health endpoint responds). This is the automated version of the manual fresh-clone validation used throughout this project's development. Note: only 3.12 was actually exercised in the development environment (see the Python badge) — 3.10/3.11 are declared supported (`pyproject.toml`'s `requires-python`) but CI is their first real test; if either fails there, trust that over the claim here.

### Using this as a library instead of deploying the dashboard

`pyproject.toml` makes `pip install -e .` work — genuinely tested, including importing and fitting a model from a separate directory outside the project entirely, not just "the file exists." It exposes the same flat top-level packages every module already imports (`data`, `models`, `labeling`, `evaluation`, `dashboard` — not a `regime_detection.*` namespace, see "Running the project" above), which comes with a real caveat: those are common enough names that installing this into a Python environment shared with other projects risks a collision. Fine inside this project's own venv or the Docker image above; think twice before installing it into a general-purpose one.

### Before deploying somewhere public

This repo doesn't include a `LICENSE` file — add one (or confirm your platform/org default) before making a deployment publicly accessible if that matters for your situation; it's a legal/business decision this build deliberately didn't make on your behalf. Everything else (synthetic demo data, generated charts, dependencies) is either originated here or a standard open-source package — see `requirements.txt`.

## Known limitations / pitfalls

Carried over from the design spec, plus implementation-specific notes found while building this:

- **State/cluster indices are arbitrary** and can permute between refits — always go through the shared labeler before comparing or displaying.
- **GMM/K-Means are scale-sensitive** — features are standardized (fit on the training period only) before fitting; skipping this lets whichever feature has the largest raw scale dominate the fit (verified empirically during development — see `tests/test_labeling.py`'s fixture, which standardizes for exactly this reason).
- **EM finds local optima** — HMM uses a manual multi-restart loop (hmmlearn has no `n_init`); GMM/K-Means use sklearn's native `n_init`.
- **GMM/K-Means flicker; HMM doesn't** — an expected property difference from HMM's temporal persistence, not a bug to smooth away (see the chart in [The four methods](#the-four-methods)).
- **K-Means "probabilities" are a heuristic**, not calibrated — flagged via `probabilities_are_calibrated` and labeled as such in the dashboard.
- **Lookahead bias from centered windows** — every rolling feature uses a trailing, right-aligned window only.
- **BOCPD's default prior must be scaled to the data.** A generically "uninformative" prior (e.g. an implied variance of order 1) is badly mismatched to return-scale data (variance ~1e-4) and silently defeats detection — see the callout in [The four methods](#the-four-methods). `BOCPD.run()` derives a data-scaled prior automatically (`NormalGammaParams.from_data`) whenever no explicit prior is passed.
- **BOCPD's raw P(run length = 0) is not a usable detection signal** under a constant hazard rate — see the same callout.
- **K-Means's equal-variance assumption is a real limitation here**, not just a generic caveat — in this codebase's own demo ([Results at a glance](#results-at-a-glance)), K-Means recovers the synthetic ground truth substantially less well than HMM/GMM specifically because the high-volatility regime's spread is much larger than the others', which Euclidean-distance clustering handles poorly.
- **Overfitting regime count to one period** — validate stability across different date ranges before treating a specific `n_regimes` as settled.

## Possible extensions

**Implemented and measured:**

- **A rolling momentum feature** (`data/features.py::compute_momentum`, opt-in via `window_momentum`) — originally listed here as a candidate; built and measured instead of left as a suggestion. Short version: helps HMM (+6pp) and GMM (+12pp) substantially, and makes HMM's result far less sensitive to random seed — but slightly *hurts* K-Means, consistent with its already-diagnosed equal-variance weakness. Full write-up, including why 60 trading days and why a 100-day window catastrophically fails, in [`docs/momentum_extension_results.md`](docs/momentum_extension_results.md):

  ![Bar chart comparing baseline vs. momentum-extended accuracy for HMM, GMM, and K-Means](docs/images/momentum_extension.png)

  Still opt-in only — the core pipeline stays exactly spec §5/§6.1 compliant unless `window_momentum` is explicitly set. Regenerate with `python docs/evaluate_momentum_extension.py`.

**Not implemented — out of scope for this build:**

- `sklearn.mixture.BayesianGaussianMixture` (Dirichlet-process prior) to infer the effective component count instead of sweeping `n_components` via BIC.
- `ruptures`-based offline changepoint detection as an explicit cross-check against the online BOCPD output (the spec calls this out as a valuable complement; `ruptures` is in `requirements.txt` and ready to use, but no wrapper module is built here).
- A streaming/pruned BOCPD implementation for very long or high-frequency series (current implementation is O(T²) time/memory by design, adequate for the single-asset daily-bar research-tool scope in [Scope](#scope--read-this-first)).
- Validation against real market data — everything above is measured on synthetic data only (see [About the demo data](#about-the-demo-data)); the momentum feature in particular has not been checked for the same effect on real returns, which have fatter tails and more autocorrelation structure than the synthetic generator produces.

## References

- hmmlearn — https://hmmlearn.readthedocs.io
- scikit-learn — https://scikit-learn.org/stable
- ruptures — https://centre-borelli.github.io/ruptures-docs
- Streamlit — https://docs.streamlit.io
- Adams, R. P., & MacKay, D. J. C. (2007). "Bayesian Online Changepoint Detection." https://arxiv.org/abs/0710.3742
- hildensia/bayesian_changepoint_detection (reference implementation) — https://github.com/hildensia/bayesian_changepoint_detection
