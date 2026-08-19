# Deployment Guide

LOB-Alpha ships as two independently deployable pieces:

| Piece | What it is | Deploys to | Directory |
|---|---|---|---|
| **API** | FastAPI wrapper around `src/` that runs the pipeline on demand and returns JSON | Railway | `api/` (root Dockerfile) |
| **Web** | Static HTML/CSS/JS dashboard, zero build step | Vercel | `web/` |

They're independent: the web dashboard works with **no** API at all (it ships with a
real, embedded pipeline run as a fallback — see [`web/demo-data.js`](web/demo-data.js)).
Deploying the API just upgrades it from "static snapshot" to "live, re-run on demand."

## 1. Deploy the API to Railway

1. Push this repo to GitHub (if you haven't already).
2. In Railway: **New Project → Deploy from GitHub repo** → select this repo.
3. Railway will detect `railway.json` and build from the root `Dockerfile` automatically
   — no manual build/start command configuration needed.
4. Once deployed, open the service's **Settings → Networking** and generate a public
   domain. Note the URL (something like `https://lob-alpha-api-production.up.railway.app`).
5. Verify it's alive: `curl https://<your-domain>/health` → `{"status":"ok"}`.
   The interactive API docs are at `https://<your-domain>/docs`.

**Optional:** in the service's **Variables** tab, set `ALLOWED_ORIGINS` to your Vercel
domain (comma-separated if you have more than one, e.g. preview + production) once you
know it, to lock down CORS instead of the default `*`:
```
ALLOWED_ORIGINS=https://lob-alpha.vercel.app,http://localhost:3000
```

The first request after a deploy or restart pre-warms the default-config cache
(n_steps=20000, seed=7) at startup, so it doesn't block your first real visitor — see
`api/main.py`'s `lifespan` handler.

**Cold start / timing:** the default run takes ~4–8s depending on Railway's CPU
allocation. Custom parameter combinations (a different `n_steps`/`seed`/etc.) are never
cached and always re-run fresh — that's the point of a live demo.

### Protecting the API with a key (optional but recommended for a public deploy)

`GET /api/pipeline/run` triggers a genuinely fresh simulation on every call with
arbitrary caller-supplied `n_steps` — left completely open, anyone can hit it
repeatedly at `n_steps=20000` and run up compute. `GET /api/pipeline/demo` and `/health`
are cheap (cached / no compute) and **always stay open** regardless of this setting, so
the public dashboard's default view never needs a key.

To turn on protection, set one environment variable in Railway's **Variables** tab:

```
API_KEY=<a long random string>
```

Generate one with, e.g. `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`.
Leaving `API_KEY` unset keeps the API fully open (the default) — fine for a low-stakes
personal demo.

Once set, `/api/pipeline/run` requires a matching `X-API-Key` header (see
[`api/auth.py`](api/auth.py)) and returns `401` without one. The dashboard's "Custom Run"
form has an **API Key** field for this — entered there, the key is kept in that
browser tab's `sessionStorage` only (cleared on tab close) and is **never** written into
`config.js` or any other file that gets deployed.

**Be clear-eyed about what this does and doesn't protect against**, because the
dashboard is a 100% static site with no server of its own: a key typed into the browser
still travels to the API as a plain HTTP header, visible to that visitor in their own
browser's network tab if they go looking. What this setup *does* achieve is keeping the
key out of the public GitHub repo and out of the JS bundle every visitor's browser
downloads — it stops casual scraping/abuse of the compute-heavy endpoint, not a
motivated visitor from seeing a key they were already given. If you need to stop even
that, the next step up is a small Vercel serverless function that holds the real key
server-side and proxies requests to Railway — not included here, since it changes the
frontend from "pure static, zero build step" to "static + one function," which is a
deliberate scope line this project draws (see [Live Deployment](README.md#deployment)
in the README for why zero-build-step was the priority).

## 2. Deploy the Web Dashboard to Vercel

1. Before deploying, point it at your Railway API: edit
   [`web/config.js`](web/config.js) and set
   ```js
   window.API_BASE_URL = "https://<your-railway-domain>";
   ```
   Leave it as `""` to deploy a fully static version that never calls a live API (still
   shows real, embedded results — just not re-computable on demand).
2. In Vercel: **New Project → Import Git Repository** → select this repo.
3. Set the **Root Directory** to `web`.
4. Framework preset: **Other** (this is a plain static site — no build command, no
   output directory override needed; Vercel serves `web/index.html` and its siblings
   directly).
5. Deploy. That's it — there's no build step to fail.

## 3. Verify the two are talking to each other

Open your Vercel URL. The status bar at the top should read:
- 🟢 **"Live — API run in N.NNs..."** if `API_BASE_URL` is set correctly and reachable, or
- 🟡 **"Static snapshot..."** if `API_BASE_URL` is empty, or if the API call failed (check
  the browser console — most likely cause is a CORS misconfiguration if you tightened
  `ALLOWED_ORIGINS` before confirming the exact Vercel domain).

If you set `API_KEY`, the initial load should still work with no key entered (it hits
the always-open `/api/pipeline/demo`). Clicking **Run Pipeline** without a key should
fail with a clear "requires an API key" message rather than a generic error; entering
the correct key and retrying should succeed.

## Local development

```bash
# API (from the project root)
pip install -r api/requirements.txt
uvicorn api.main:app --reload
# -> http://localhost:8000, docs at /docs
# optional: export API_KEY=whatever-you-want   (before starting uvicorn, to test the protected path locally)

# Web (from web/, in a second terminal)
cd web
python3 -m http.server 3000    # or: npx serve .
# edit config.js: window.API_BASE_URL = "http://localhost:8000";
# -> http://localhost:3000
```

## Testing before you deploy

```bash
# Backend: pipeline_service.py + auth.py logic (framework-free, no fastapi needed to test)
pytest tests/test_api_pipeline_service.py tests/test_auth.py -v

# Frontend: chart geometry math (framework-free, no browser needed to test)
cd web && npm test
```

Neither test suite needs the actual deployment target (FastAPI/uvicorn or a browser) to
run — see `api/pipeline_service.py`'s, `api/auth.py`'s, and `web/charts.js`'s module
docstrings for why that separation was deliberate.

## Architecture recap

```
                     ┌─────────────────────┐
  Vercel (web/)  ───▶│   FastAPI (Railway)  │───▶  src/ pipeline
  static dashboard    │   api/main.py        │      (unchanged --
  fetch()'s JSON      │   ↳ pipeline_service │       same code as
                     └─────────────────────┘       `python -m src.pipeline`)
```

The API is a thin HTTP wrapper; all the actual research code in `src/` is untouched by
any of this -- deploying does not change what the pipeline computes, only how you reach it.
