"""Divide texto plano en fragmentos, uno por párrafo.

Un párrafo es lo que separa una línea en blanco. Si el archivo no tiene
párrafos separados, el documento entero es un solo fragmento.
"""

from __future__ import annotations

import re

from mini_rag.domain.models import Chunk

_PARAGRAPHS = re.compile(r"\n\s*\n")


def split_plain_text(text: str, source: str) -> list[Chunk]:
    """Devuelve un fragmento por párrafo, con secciones numeradas."""
    paragraphs = [part.strip() for part in _PARAGRAPHS.split(text) if part.strip()]
    if not paragraphs:
        return []
    if len(paragraphs) == 1:
        return [Chunk.from_text(source=source, section="Documento", text=paragraphs[0])]
    return [
        Chunk.from_text(source=source, section=f"Párrafo {number}", text=paragraph)
        for number, paragraph in enumerate(paragraphs, start=1)
    ]
