"""Ports the application depends on.

Each port is a small contract. The adapters (NVIDIA, in-memory index, file
loader) live in ``infrastructure`` and can be replaced without touching the
use case.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mini_rag.domain.models import Chunk, RetrievedChunk


class DocumentSource(Protocol):
    """Loads the chunks of the source document."""

    def load(self) -> Sequence[Chunk]:
        """Return the document split into chunks."""
        ...


class Embedder(Protocol):
    """Turns texts into vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text."""
        ...


class ChunkIndex(Protocol):
    """Stores vectors and returns the closest chunks."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Index the chunks with their vectors."""
        ...

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        """Return at most ``limit`` chunks, best match first."""
        ...


class LanguageModel(Protocol):
    """Generates the final answer from a prompt."""

    def complete(self, prompt: str) -> str:
        """Return the model output for the given prompt."""
        ...
