"""Caso de uso: recuperar los fragmentos que sostienen una respuesta.

Mide la recuperación sin llamar al modelo de chat: solo vectoriza la pregunta y
busca en el índice. Sirve para inspeccionar el índice por su cuenta.
"""

from __future__ import annotations

from mini_rag.domain.models import Citation, EmbeddingInput
from mini_rag.domain.ports import ChunkIndex, Embedder


class RetrieveChunks:
    """Devuelve los fragmentos más cercanos a la pregunta, el mejor primero."""

    def __init__(self, index: ChunkIndex, embedder: Embedder, top_k: int = 3) -> None:
        if top_k < 1:
            raise ValueError("top_k debe ser al menos 1")
        self._index = index
        self._embedder = embedder
        self._top_k = top_k

    def __call__(self, question: str) -> tuple[Citation, ...]:
        if not question.strip():
            raise ValueError("la pregunta no puede estar vacía")

        vector = self._embedder.embed_query(EmbeddingInput.from_text(question))
        retrieved = self._index.search(vector, limit=self._top_k)
        return tuple(Citation.from_retrieved(item) for item in retrieved)
