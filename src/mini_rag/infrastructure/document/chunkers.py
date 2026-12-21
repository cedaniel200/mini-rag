"""Estrategias de troceado de bloques en fragmentos."""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import Block, Chunk


class BlocksChunker:
    """Un fragmento por bloque, sin partir el contenido."""

    def fingerprint(self) -> str:
        return "blocks"

    def chunk(self, source: str, blocks: Sequence[Block]) -> list[Chunk]:
        return [
            Chunk(source=source, section=block.section, parts=block.parts, page=block.page)
            for block in blocks
        ]
