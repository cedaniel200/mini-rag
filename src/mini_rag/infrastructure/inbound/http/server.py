"""Arranque del servidor HTTP opcional."""

from __future__ import annotations

import os

from dotenv import load_dotenv

DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8000


def main() -> int:
    try:
        import uvicorn

        from mini_rag.infrastructure.inbound.http.app import create_app
    except ImportError as error:
        raise SystemExit("HTTP no está instalado. Instálalo con `uv sync --extra http`.") from error

    load_dotenv()
    host = os.getenv("MINI_RAG_HTTP_HOST", DEFAULT_HTTP_HOST)
    try:
        port = int(os.getenv("MINI_RAG_HTTP_PORT", str(DEFAULT_HTTP_PORT)))
    except ValueError:
        raise SystemExit("MINI_RAG_HTTP_PORT debe ser un entero") from None
    uvicorn.run(create_app(), host=host, port=port)
    return 0
