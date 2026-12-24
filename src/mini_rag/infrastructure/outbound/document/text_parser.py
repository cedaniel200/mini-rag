"""Divide texto plano en bloques, uno por párrafo.

Un párrafo es lo que separa una línea en blanco. Si el archivo no tiene
párrafos separados, el documento entero es un solo bloque.
"""

from __future__ import annotations

import re

from mini_rag.domain.models import Block

_PARAGRAPHS = re.compile(r"\n\s*\n")


def extract_text_blocks(text: str) -> list[Block]:
    """Devuelve un bloque por párrafo, con secciones numeradas."""
    paragraphs = [part.strip() for part in _PARAGRAPHS.split(text) if part.strip()]
    if not paragraphs:
        return []
    if len(paragraphs) == 1:
        return [Block.from_text(section="Documento", text=paragraphs[0])]
    return [
        Block.from_text(section=f"Párrafo {number}", text=paragraph)
        for number, paragraph in enumerate(paragraphs, start=1)
    ]
