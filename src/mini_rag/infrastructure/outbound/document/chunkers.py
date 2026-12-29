"""Estrategias de troceado de bloques en fragmentos."""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import Block, Chunk
from mini_rag.domain.ports import Chunker
from mini_rag.infrastructure.outbound.document.config import ChunkerConfig


class BlocksChunker:
    """Un fragmento por bloque, sin partir el contenido."""

    def fingerprint(self) -> str:
        return "blocks"

    def chunk(self, source: str, blocks: Sequence[Block]) -> list[Chunk]:
        return [
            Chunk(source=source, section=block.section, parts=block.parts, page=block.page)
            for block in blocks
        ]


class SizeLimitedChunker:
    """Parte los bloques que superan un límite de caracteres, con solapamiento.

    Los bloques con media se conservan enteros: partir su texto exigiría decidir
    a qué fragmento pertenece la media.
    """

    def __init__(self, max_chars: int, overlap: int) -> None:
        if max_chars < 1:
            raise ValueError("el tamaño máximo debe ser al menos 1")
        if overlap < 0 or overlap >= max_chars:
            raise ValueError("el solapamiento debe estar entre 0 y el tamaño máximo - 1")
        self._max_chars = max_chars
        self._overlap = overlap

    def fingerprint(self) -> str:
        return f"size:{self._max_chars}:{self._overlap}"

    def chunk(self, source: str, blocks: Sequence[Block]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in blocks:
            chunks.extend(self._chunks_for(source, block))
        return chunks

    def _chunks_for(self, source: str, block: Block) -> list[Chunk]:
        if block.media or len(block.text) <= self._max_chars:
            return [Chunk(source=source, section=block.section, parts=block.parts, page=block.page)]
        return [
            Chunk.from_text(
                source=source,
                section=block.section,
                text=piece,
                page=block.page,
            )
            for piece in _windows(block.text, self._max_chars, self._overlap)
        ]


def build_chunker(config: ChunkerConfig) -> Chunker:
    """Construye la estrategia configurada; falla claro si no existe."""
    if config.strategy == "blocks":
        return BlocksChunker()
    if config.strategy == "size":
        return SizeLimitedChunker(config.max_chars, config.overlap)
    known = ", ".join(sorted({"blocks", "size"}))
    raise ValueError(f"chunker desconocido: {config.strategy!r}. Conocidos: {known}")


def _windows(text: str, size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            pieces.append(piece)
        if start + size >= len(text):
            break
        start += size - overlap
    return pieces
