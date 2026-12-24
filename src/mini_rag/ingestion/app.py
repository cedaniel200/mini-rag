"""Entrada de ingesta: indexa los documentos configurados."""

from __future__ import annotations

import sys

from dotenv import load_dotenv

from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_ingest


def main() -> int:
    load_dotenv()
    try:
        settings = Settings.from_env()
        count = build_ingest(settings)()
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(ingest_message(count))
    return 0


def ingest_message(count: int) -> str:
    if count == 0:
        return "El índice ya estaba al día."
    return f"{count} fragmentos indexados."
