# ============================================================
# Pellets Analyzer — Dockerfile
# Сборка с компилятором отдельно от рантайма: в финальном
# образе нет gcc/g++ и CUDA-пакета nvidia, который тянет xgboost.
# ============================================================

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libffi-dev \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv

COPY requirements.txt .
COPY lab/requirements-ml.txt lab/requirements-ml.txt
RUN pip install --upgrade pip && \
    pip install -r requirements.txt -r lab/requirements-ml.txt && \
    rm -rf /opt/venv/lib/python3.11/site-packages/nvidia

COPY main.py .
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY lab/ ./lab/

ENV PELLET_LAB_PATH=/app/lab \
    PYTHONPATH=/app/lab

RUN python scripts/build_v2_artifact.py --out /opt/models/v2


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PELLET_LAB_PATH=/app/lab \
    PYTHONPATH=/app/lab \
    PELLET_MODEL_DIR=/app/models/v2 \
    MODEL_VERSION=legacy

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gosu \
    libgomp1 \
    libffi8 \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models/v2 /app/models/v2
COPY main.py .
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY lab/ ./lab/
COPY templates/ ./templates/
COPY static/ ./static/

RUN mkdir -p data Uploads sessions static/assets/images app/services/models /app/models/v2

COPY entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/health', timeout=5)" || exit 1

ENTRYPOINT ["/entrypoint.sh"]
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "2", "--preload", "--timeout", "120", "main:app"]
