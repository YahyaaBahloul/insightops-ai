# syntax=docker/dockerfile:1.7
# InsightOps AI — Production FastAPI + Neuro-Symbolic Backend Image
# Multi-stage, non-root, zero dev/test dependencies, zero PyTorch bloat.

FROM python:3.12-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install third-party runtime dependencies first for optimal Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source, Alembic migrations, and structured M6 ablation summary
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic
COPY docs/experiments/m6_ablation_summary.json ./docs/experiments/m6_ablation_summary.json

# Install the insightops package non-editably into /app/.venv
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim-trixie AS runtime

# Minimal native runtime library required by ONNX Runtime / Z3 / DuckDB on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged system user and group
RUN groupadd --system --gid 10001 insightops \
    && useradd --system --uid 10001 --gid insightops --home-dir /app --shell /usr/sbin/nologin insightops

WORKDIR /app

# Copy compiled virtualenv and runtime assets owned by non-root user
COPY --from=builder --chown=insightops:insightops /app/.venv /app/.venv
COPY --from=builder --chown=insightops:insightops /app/alembic.ini /app/alembic.ini
COPY --from=builder --chown=insightops:insightops /app/alembic /app/alembic
COPY --from=builder --chown=insightops:insightops /app/docs/experiments/m6_ablation_summary.json /app/docs/experiments/m6_ablation_summary.json

# Pre-create writable ONNX cache directory for FastEmbed
RUN mkdir -p /app/.cache/fastembed \
    && chown -R insightops:insightops /app/.cache

ENV PATH="/app/.venv/bin:${PATH}" \
    HOME="/app" \
    FASTEMBED_CACHE_PATH="/app/.cache/fastembed" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INSIGHTOPS_APP_ENV="production" \
    INSIGHTOPS_HOST="0.0.0.0" \
    INSIGHTOPS_PORT="8000" \
    INSIGHTOPS_LOG_FORMAT="json" \
    MLFLOW_DISABLE_AGENT_HINT="1"

USER insightops

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=3)"]

CMD ["uvicorn", "insightops.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
