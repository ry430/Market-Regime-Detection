# Deploys the FastAPI wrapper around src/ as a single container on Railway.
# Built from the PROJECT ROOT (not api/) so this can COPY src/ as well --
# the API imports from it directly, there's no duplicated pipeline code.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY src/ ./src/
COPY api/ ./api/

# Railway injects $PORT at runtime; default to 8000 for local `docker run`.
# Shell form (not exec-array form) so ${PORT} actually gets substituted.
ENV PORT=8000
EXPOSE 8000
CMD python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT}
