"""Índice vectorial en memoria construido sobre numpy.

El documento es pequeño, así que una multiplicación de matrices basta y todo
el ranking cabe en unas pocas líneas. Una base de datos vectorial añadiría una
dependencia operativa sin cambiar lo que hace la app.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mini_rag.domain.models import Chunk, RetrievedChunk


class NumpyIndex:
    """``ChunkIndex`` que ordena los fragmentos por similitud de coseno."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunks = list(chunks)
        if not chunks:
            return

        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("cada fragmento necesita exactamente un vector")
        if self._matrix is not None and matrix.shape[1] != self._matrix.shape[1]:
            raise ValueError("la dimensión del vector no coincide con la del índice")

        self._matrix = _stack(self._matrix, _normalize(matrix))
        self._chunks.extend(chunks)

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        if not self._chunks or self._matrix is None or limit <= 0:
            return []

        query = np.asarray(vector, dtype=float)
        if query.ndim != 1:
            raise ValueError("el vector debe ser de una dimensión")
        if query.shape[0] != self._matrix.shape[1]:
            raise ValueError("la dimensión del vector no coincide con la del índice")

        norm = np.linalg.norm(query)
        if norm == 0:
            return []

        scores = self._matrix @ (query / norm)
        best = np.argsort(scores)[::-1][:limit]
        return [RetrievedChunk(chunk=self._chunks[i], score=float(scores[i])) for i in best]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _stack(current: np.ndarray | None, new: np.ndarray) -> np.ndarray:
    if current is None:
        return new
    return np.vstack([current, new])
