"""
main.py
-------
FastAPI application exposing the LOB-Alpha pipeline as an HTTP API.
All the actual computation lives in pipeline_service.py, which is plain,
framework-free Python and independently tested -- this file is intentionally
thin: routing, validation error -> HTTP status mapping, and CORS.

Run locally:    uvicorn api.main:app --reload
Docs:           http://localhost:8000/docs  (FastAPI's auto-generated OpenAPI UI)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.auth import check_api_key, is_auth_enabled
from api.pipeline_service import (
    run_pipeline_for_api,
    get_demo_result,
    PipelineError,
    MIN_N_STEPS,
    MAX_N_STEPS,
    DEFAULT_N_STEPS,
    DEFAULT_SEED,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lob-alpha-api")


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """FastAPI dependency wrapping api.auth.check_api_key -- the actual
    comparison logic lives there (and is tested there) with no FastAPI
    import, so this function is deliberately just glue: extract the header,
    delegate, translate a failed check into a 401."""
    if not check_api_key(x_api_key):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-API-Key header. This endpoint runs a fresh "
                   "simulation on demand and is key-protected to prevent abuse; the "
                   "cached /api/pipeline/demo endpoint needs no key.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: pre-warm the default-config cache so the first real visitor never
    # pays the ~4-5s pipeline cost -- only non-default parameter combinations
    # trigger a fresh, on-demand run. This runs before the server accepts any
    # requests, so the brief synchronous blocking here is harmless.
    try:
        logger.info("Pre-warming demo cache (n_steps=%s, seed=%s)...", DEFAULT_N_STEPS, DEFAULT_SEED)
        get_demo_result()
        logger.info("Demo cache ready.")
    except Exception:
        logger.exception("Demo cache pre-warm failed; will compute lazily on first request instead.")
    yield
    # Shutdown: nothing to clean up.


app = FastAPI(
    title="LOB-Alpha API",
    description="Runs the LOB-Alpha microstructure-alpha research pipeline on demand "
                "and returns results as JSON: signal quality, backtest performance by "
                "execution style, and the data behind every chart in the project README.",
    version="1.0.0",
    lifespan=lifespan,
)

# Vercel preview/prod URLs vary per-deploy, so default to permissive CORS for this
# public demo API; set ALLOWED_ORIGINS (comma-separated) in Railway's env vars to
# restrict it once you know your Vercel domain.
_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*")
origins = ["*"] if _allowed_origins.strip() == "*" else [o.strip() for o in _allowed_origins.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "name": "LOB-Alpha API",
        "docs": "/docs",
        "endpoints": ["/health", "/api/pipeline/demo", "/api/pipeline/run"],
        "auth": {
            "pipeline_run_requires_key": is_auth_enabled(),
            "header": "X-API-Key",
        },
        "source": "https://github.com/Kartik281204/lob-alpha",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/pipeline/demo")
def pipeline_demo():
    """Instant (cached) result at the README's headline configuration: n_steps=20000, seed=7."""
    try:
        return get_demo_result()
    except Exception as e:
        logger.exception("Demo pipeline run failed")
        raise HTTPException(status_code=500, detail=f"Pipeline run failed: {e}")


@app.get("/api/pipeline/run")
def pipeline_run(
    n_steps: int = Query(DEFAULT_N_STEPS, ge=MIN_N_STEPS, le=MAX_N_STEPS,
                          description="Number of simulated LOB events"),
    seed: int = Query(DEFAULT_SEED, ge=0, description="Random seed for the simulator"),
    horizon: int = Query(50, ge=5, le=500, description="Forward-return prediction horizon, in steps"),
    seq_len: int = Query(20, ge=5, le=200, description="Rolling feature window length fed to the models"),
    signal_quantile: float = Query(0.1, ge=0.01, le=0.49,
                                    description="Trade only the top/bottom this fraction of predictions"),
    _auth: None = Depends(require_api_key),
):
    """Run the pipeline with custom parameters. Uncached -- a genuinely fresh run,
    typically a few seconds depending on n_steps. Protected by X-API-Key if the
    API_KEY environment variable is set; open if it isn't (see api/auth.py)."""
    if (n_steps, seed, horizon, seq_len, signal_quantile) == (DEFAULT_N_STEPS, DEFAULT_SEED, 50, 20, 0.1):
        return get_demo_result()  # identical to the demo config -- serve the cached copy
    try:
        return run_pipeline_for_api(n_steps=n_steps, seed=seed, horizon=horizon,
                                     seq_len=seq_len, signal_quantile=signal_quantile)
    except PipelineError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Pipeline run failed")
        raise HTTPException(status_code=500, detail=f"Pipeline run failed: {e}")
