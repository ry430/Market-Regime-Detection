# Dockerfile
#
# Containerizes the Streamlit dashboard (spec §6.9's "primary demonstration
# artifact") for deployment to any container platform: Docker Compose /
# Docker Desktop locally, or a cloud runner (Render, Railway, Fly.io, Cloud
# Run, ECS, ...). See README.md § Deployment for platform-specific notes.
#
# NOT included here: the CLI demo script, the test suite, or the
# docs/generate_*.py chart/asset generators -- those are dev-time tools,
# not part of the deployed app. Run them locally or in CI (see
# .github/workflows/ci.yml), not in the production image.

FROM python:3.12-slim

# hmmlearn, scikit-learn, scipy, numpy, and pandas all ship manylinux wheels
# for this base image's platform (verified during development: a plain
# `pip download` pulled .whl for every one of them, no sdist/compilation) --
# no build-essential / gcc needed, which keeps this image small and the
# build fast.
WORKDIR /app

# Dependencies before source: this layer only invalidates when
# requirements.txt changes, not on every source edit, so rebuilds during
# normal development stay fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Demo CSVs (data/*.csv) and the dashboard's icon (docs/brand/icon.png) are
# copied in with everything else, so the container serves immediately on
# first request. If they're ever absent (e.g. a build from a source tree
# that excludes them), dashboard/app.py regenerates them automatically --
# see dashboard/app.py::_ensure_demo_data and the icon's emoji fallback.
# `docker compose up` (see docker-compose.yml) also mounts data/ as a
# volume so anything generated or swapped in persists across restarts.

EXPOSE 8501

# Streamlit's own health endpoint (verified during development: returns
# HTTP 200 with body "ok"). Respects $PORT so this still works if the
# platform remaps the listening port.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health', timeout=3)" || exit 1

# --server.address=0.0.0.0: bind all interfaces, required inside a container
#   (Streamlit's default, localhost-only, is unreachable from outside it).
# --server.port=${PORT:-8501}: several platforms (Render, Railway, Heroku-style
#   buildpacks, Cloud Run) inject $PORT and expect the app to bind to it;
#   falls back to Streamlit's own default (8501) when unset, e.g. plain
#   `docker run` or docker-compose.
CMD ["sh", "-c", "streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
