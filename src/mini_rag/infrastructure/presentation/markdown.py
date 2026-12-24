"""Limpieza de Markdown para salidas de texto plano.

``strip_markdown`` procesa un texto completo y ``strip_markdown_stream`` aplica
las mismas reglas sobre un flujo de fragmentos, sin esperar la respuesta entera.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)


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
