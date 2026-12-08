"""Punto de entrada por línea de comandos: una pregunta entra, una respuesta sale."""

from __future__ import annotations

import argparse
import sys

from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mini-rag",
        description="Responde preguntas sobre un documento Markdown.",
    )
    parser.add_argument("question", nargs="+", help="la pregunta")
    args = parser.parse_args(argv)

    try:
        app = build_app(Settings.from_env())
        answer = app(" ".join(args.question))
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(answer.text)
    if answer.sources:
        print(f"\nFuentes: {', '.join(answer.sources)}")
    return 0
