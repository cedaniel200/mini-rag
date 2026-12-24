"""Índice vectorial en memoria construido sobre numpy.

El documento es pequeño, así que una multiplicación de matrices basta y todo
el ranking cabe en unas pocas líneas. Una base de datos vectorial añadiría una
dependencia operativa sin cambiar lo que hace la app.

Cuando se indica una carpeta, el índice se guarda en disco: la ingesta y la
consulta pueden ser procesos distintos sin volver a vectorizar el documento.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mini_rag.domain.models import Chunk, RetrievedChunk
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record

_MATRIX_FILE = "matrix.npy"
_CHUNKS_FILE = "chunks.json"
DEFAULT_NUMPY_INDEX_DIR = "index"


@dataclass(frozen=True, slots=True)
class NumpyIndexConfig:
    """Carpeta donde se guarda el índice numpy."""

    path: Path

    @classmethod
    def from_env(cls) -> NumpyIndexConfig:
        return cls(path=Path(os.getenv("MINI_RAG_INDEX_DIR", DEFAULT_NUMPY_INDEX_DIR)))

    def fingerprint(self) -> str:
        return "numpy"


def config_from_env() -> NumpyIndexConfig:
    return NumpyIndexConfig.from_env()


def create_index(config: NumpyIndexConfig) -> ChunkIndex:
    return NumpyIndex(config.path)


class NumpyIndex:
    """``ChunkIndex`` que ordena los fragmentos por similitud de coseno."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        if path is not None:
            self._load()

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunks = list(chunks)
        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("cada fragmento necesita exactamente un vector")

        self._chunks = chunks
        self._matrix = _normalize(matrix) if chunks else None
        self._save()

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

    def _load(self) -> None:
        assert self._path is not None
        matrix_file = self._path / _MATRIX_FILE
        chunks_file = self._path / _CHUNKS_FILE
        if not matrix_file.exists() or not chunks_file.exists():
            return

        self._matrix = np.load(matrix_file)
        rows = json.loads(chunks_file.read_text(encoding="utf-8"))
        self._chunks = [chunk_from_record(row) for row in rows]

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.mkdir(parents=True, exist_ok=True)
        np.save(self._path / _MATRIX_FILE, self._matrix)
        rows = [chunk_to_record(chunk) for chunk in self._chunks]
        (self._path / _CHUNKS_FILE).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
