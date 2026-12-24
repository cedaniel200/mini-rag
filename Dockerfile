# syntax=docker/dockerfile:1

# Requiere BuildKit: el cache mount de uv (RUN --mount=type=cache) solo
# existe con BuildKit activo (por defecto en Docker moderno).
#
# Stages:
#   builder  construye las dependencias de producción (sin paquete editable).
#   dev      fuentes + tests + herramientas de desarrollo (pytest, ruff...).
#   qa       dependencias de producción + capa interna mini_rag.qa (one-shot).
#   runtime  imagen de producción (último stage: target por defecto).
FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# 1) Dependencias primero: si solo cambia src/, esta capa se reutiliza.
COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
        --extra http --extra postgres --extra qdrant

# 2) Código fuente y luego el proyecto en .venv (no editable).
COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable \
        --extra http --extra postgres --extra qdrant

# Solo desarrollo y certificación con tests: no desplegar como imagen.
FROM builder AS dev

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && chown app:app /app

COPY --chown=app:app .env.example ./
COPY --chown=app:app tests ./tests
COPY --chown=app:app scripts ./scripts

# Instala las herramientas de desarrollo y reinstala el proyecto en editable
# para que mini_rag.qa y las fuentes de src/ estén accesibles.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra dev --extra http --extra postgres --extra qdrant

USER app

CMD ["bash"]

# QA/certificación: mismas dependencias de producción que runtime y la capa
# interna mini_rag.qa accesible desde src/ (sin tests ni herramientas dev).
FROM python:3.12-slim-bookworm AS qa

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app /data/index /data/documentos \
    && chown -R app:app /app /data

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/src /app/src

USER app

CMD ["python", "-m", "mini_rag.qa.retrieve", "--help"]

# Imagen de producción: último stage para que `docker build .` sin --target
# siga construyendo runtime, sin mini_rag.qa ni tests.
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app /data/index /data/documentos \
    && chown -R app:app /app /data

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('MINI_RAG_HTTP_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

CMD ["mini-rag-http"]
