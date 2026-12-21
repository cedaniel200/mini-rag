"""Divide un documento Markdown en fragmentos, uno por sección de nivel 2.

La regla es deliberadamente simple: cada encabezado ``##`` abre un fragmento y
el propio encabezado pasa a ser el nombre de la sección. Basta para un
documento escrito con una idea por sección, y mantiene la recuperación
explicable.
"""

from __future__ import annotations

import re

from mini_rag.domain.models import Chunk

_HEADING = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def split_markdown(text: str, source: str) -> list[Chunk]:
    """Devuelve un fragmento por sección, ignorando lo anterior al primero."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return _single_chunk(text, source)

    chunks: list[Chunk] = []
    for position, match in enumerate(matches):
        start = match.end()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            chunks.append(Chunk.from_text(source=source, section=match.group(1).strip(), text=body))
    return chunks


def _single_chunk(text: str, source: str) -> list[Chunk]:
    body = text.strip()
    if not body:
        return []
    return [Chunk.from_text(source=source, section="Documento", text=body)]
