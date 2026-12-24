"""Divide un documento Markdown en bloques, uno por sección de nivel 2.

La regla es deliberadamente simple: cada encabezado ``##`` abre un bloque y
el propio encabezado pasa a ser el nombre de la sección. Basta para un
documento escrito con una idea por sección, y mantiene la recuperación
explicable.
"""

from __future__ import annotations

import re

from mini_rag.domain.models import Block

_HEADING = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def extract_markdown_blocks(text: str) -> list[Block]:
    """Devuelve un bloque por sección, ignorando lo anterior al primero."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return _single_block(text)

    blocks: list[Block] = []
    for position, match in enumerate(matches):
        start = match.end()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            blocks.append(Block.from_text(section=match.group(1).strip(), text=body))
    return blocks


def _single_block(text: str) -> list[Block]:
    body = text.strip()
    if not body:
        return []
    return [Block.from_text(section="Documento", text=body)]
