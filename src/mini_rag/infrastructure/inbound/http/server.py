"""Arranque del servidor HTTP opcional."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

from mini_rag.infrastructure.inbound.http.config import HttpConfig

DEFAULT_LOG_LEVEL = "INFO"


def main() -> int:
    try:
        import uvicorn

        from mini_rag.infrastructure.inbound.http.app import create_app
    except ImportError as error:
        raise SystemExit("HTTP no está instalado. Instálalo con `uv sync --extra http`.") from error

    load_dotenv()
    try:
        config = HttpConfig.from_env()
        configure_logging()
        app = create_app(http_config=config)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    uvicorn.run(app, host=config.host, port=config.port)
    return 0


def configure_logging() -> None:
    """Configura el logging con formato de línea única para eventos JSON."""
    level = parse_log_level(os.getenv("MINI_RAG_LOG_LEVEL", DEFAULT_LOG_LEVEL))
    logging.basicConfig(level=level, format="%(message)s")
    logging.getLogger("mini_rag").setLevel(level)


def parse_log_level(raw: str) -> int:
    """Convierte el nombre de nivel en la constante equivalente de ``logging``."""
    value = raw.strip().upper() or DEFAULT_LOG_LEVEL
    level = logging.getLevelName(value)
    if not isinstance(level, int):
        raise ValueError(
            f"MINI_RAG_LOG_LEVEL no es un nivel válido: {raw!r}. "
            "Usa DEBUG, INFO, WARNING, ERROR o CRITICAL."
        )
    return level
