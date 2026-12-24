"""Punto de entrada por línea de comandos.

Dos comandos: ``ingest`` indexa el documento y ``ask`` responde una pregunta.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Iterator, Sequence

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
    ask.add_argument("--markdown", action="store_true", help="conserva el formato Markdown")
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
            shown = tokens if args.markdown else strip_markdown_stream(tokens)
            for token in shown:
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

    print(answer.text if args.markdown else strip_markdown(answer.text))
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


def strip_markdown_stream(tokens: Iterable[str]) -> Iterator[str]:
    """Aplica las reglas de ``strip_markdown`` sobre un flujo de fragmentos.

    Mantiene solo el estado necesario para reconocer marcas partidas entre
    fragmentos (encabezados, negritas y código inline) y emite el texto en
    cuanto deja de ser ambiguo.
    """
    stream_filter = _MarkdownStreamFilter()
    for token in tokens:
        clean = stream_filter.feed(token)
        if clean:
            yield clean
    tail = stream_filter.finish()
    if tail:
        yield tail


class _MarkdownStreamFilter:
    """Encadena los filtros incrementales en el mismo orden que ``strip_markdown``."""

    def __init__(self) -> None:
        self._heading = _HeadingFilter()
        self._bold = _BoldFilter()
        self._code = _CodeFilter()

    def feed(self, text: str) -> str:
        text = self._heading.feed(text)
        text = self._bold.feed(text)
        return self._code.feed(text)

    def finish(self) -> str:
        text = self._heading.finish()
        text = self._bold.feed(text) + self._bold.finish()
        return self._code.feed(text) + self._code.finish()


class _HeadingFilter:
    r"""Quita ``#{1,6}\s+`` al inicio de línea, como ``_HEADING``."""

    def __init__(self) -> None:
        self._at_line_start = True
        self._hashes = 0
        self._in_prefix = False

    def feed(self, text: str) -> str:
        out: list[str] = []
        for char in text:
            if self._in_prefix:
                if char.isspace():
                    continue
                out.append(char)
                self._in_prefix = False
                self._at_line_start = False
                continue
            if self._at_line_start:
                if char == "#":
                    self._hashes += 1
                    if self._hashes > 6:
                        out.append("#" * self._hashes)
                        self._hashes = 0
                        self._at_line_start = False
                    continue
                if self._hashes:
                    if char.isspace():
                        self._hashes = 0
                        self._in_prefix = True
                        continue
                    out.append("#" * self._hashes)
                    self._hashes = 0
                out.append(char)
                if char != "\n":
                    self._at_line_start = False
                continue
            out.append(char)
            if char == "\n":
                self._at_line_start = True
        return "".join(out)

    def finish(self) -> str:
        if not self._hashes:
            return ""
        text = "#" * self._hashes
        self._hashes = 0
        return text


class _BoldFilter:
    """Quita ``**...**`` sin cruzar líneas, como ``_BOLD``."""

    def __init__(self) -> None:
        self._in_bold = False
        self._pending_star = False
        self._content = 0

    def feed(self, text: str) -> str:
        out: list[str] = []
        for char in text:
            if char == "*":
                if self._pending_star:
                    self._pending_star = False
                    if self._in_bold:
                        if self._content == 0:
                            out.append("****")
                        self._in_bold = False
                    else:
                        self._in_bold = True
                    self._content = 0
                else:
                    self._pending_star = True
                continue
            if self._pending_star:
                out.append("*")
                self._pending_star = False
            if char == "\n" and self._in_bold:
                self._in_bold = False
                self._content = 0
            out.append(char)
            if self._in_bold:
                self._content += 1
        return "".join(out)

    def finish(self) -> str:
        if not self._pending_star:
            return ""
        self._pending_star = False
        return "*"


class _CodeFilter:
    """Quita los backticks de ``code`` y conserva el contenido."""

    def __init__(self) -> None:
        self._in_code = False
        self._content = 0

    def feed(self, text: str) -> str:
        out: list[str] = []
        for char in text:
            if char == "`":
                if self._in_code:
                    if self._content == 0:
                        out.append("``")
                    self._in_code = False
                else:
                    self._in_code = True
                self._content = 0
                continue
            if self._in_code:
                self._content += 1
            out.append(char)
        return "".join(out)

    def finish(self) -> str:
        if not self._in_code or self._content:
            return ""
        self._in_code = False
        return "`"


def _ingest_message(count: int) -> str:
    if count == 0:
        return "El índice ya estaba al día."
    return f"{count} fragmentos indexados."
