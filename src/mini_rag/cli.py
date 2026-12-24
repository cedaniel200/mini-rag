"""Punto de entrada por línea de comandos.

Dos comandos: ``ingest`` indexa el documento y ``ask`` responde una pregunta.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import Citation
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_ask, build_freshness_check, build_ingest

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mini-rag",
        description="Responde preguntas sobre un documento Markdown.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="indexa el documento")
    ask = commands.add_parser("ask", help="responde una pregunta")
    ask.add_argument("--stream", action="store_true", help="muestra la respuesta según llega")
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
        ask = build_ask(settings)
        question = " ".join(args.question)
        if args.stream:
            citations, tokens = ask.stream(question)
            for token in tokens:
                print(token, end="", flush=True)
            print()
            _print_sections(citations)
            return 0
        answer = ask(question)
    except StaleIndexError as error:
        print(f"Error: {error}. Ejecuta `mini-rag ingest`.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(strip_markdown(answer.text))
    _print_sections(answer.citations)
    return 0


def _print_sections(citations: Sequence[Citation]) -> None:
    sections = sections_of(citations)
    if sections:
        print(f"\nSecciones consultadas: {', '.join(sections)}")


def sections_of(citations: Sequence[Citation]) -> tuple[str, ...]:
    """Nombres de sección, sin repetir y en el orden en que se recuperaron."""
    return tuple(dict.fromkeys(citation.section for citation in citations))


def strip_markdown(text: str) -> str:
    """Quita el formato que un LLM añade y una terminal no renderiza."""
    text = _HEADING.sub("", text)
    text = _BOLD.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
    return text


def _ingest_message(count: int) -> str:
    if count == 0:
        return "El índice ya estaba al día."
    return f"{count} fragmentos indexados."
