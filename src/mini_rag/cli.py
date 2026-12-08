"""Punto de entrada por línea de comandos.

Dos comandos: ``ingest`` indexa el documento y ``ask`` responde una pregunta.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from mini_rag.domain.errors import StaleIndexError
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_ask, build_freshness_check, build_ingest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mini-rag",
        description="Responde preguntas sobre un documento Markdown.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="indexa el documento")
    ask = commands.add_parser("ask", help="responde una pregunta")
    ask.add_argument("question", nargs="+", help="la pregunta")

    args = parser.parse_args(argv)
    load_dotenv()

    try:
        settings = Settings.from_env()
        if args.command == "ingest":
            count = build_ingest(settings)()
            print(_ingest_message(count))
            return 0

        build_freshness_check(settings)()
        answer = build_ask(settings)(" ".join(args.question))
    except StaleIndexError as error:
        print(f"Error: {error}. Ejecuta `mini-rag ingest`.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(answer.text)
    if answer.sources:
        print(f"\nFuentes: {', '.join(answer.sources)}")
    return 0


def _ingest_message(count: int) -> str:
    if count == 0:
        return "El índice ya estaba al día."
    return f"{count} fragmentos indexados."
