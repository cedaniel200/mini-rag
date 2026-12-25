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
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mini_rag.domain.models import (
    DEFAULT_SIMILARITY_METRIC,
    Chunk,
    RetrievedChunk,
    SimilarityMetric,
)
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record
from mini_rag.infrastructure.outbound.index.config import similarity_metric_from_env

_MATRIX_FILE = "matrix.npy"
_CHUNKS_FILE = "chunks.json"
DEFAULT_NUMPY_INDEX_DIR = "index"


@dataclass(frozen=True, slots=True)
class NumpyIndexConfig:
    """Carpeta donde se guarda el índice numpy y su métrica de similitud."""

    path: Path
    metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC

    @classmethod
    def from_env(cls) -> NumpyIndexConfig:
        return cls(
            path=Path(os.getenv("MINI_RAG_INDEX_DIR", DEFAULT_NUMPY_INDEX_DIR)),
            metric=similarity_metric_from_env(),
        )

    def fingerprint(self) -> str:
        return "numpy"


def config_from_env() -> NumpyIndexConfig:
    return NumpyIndexConfig.from_env()


def create_index(config: NumpyIndexConfig) -> ChunkIndex:
    return NumpyIndex(config.path, metric=config.metric)


class NumpyIndex:
    """``ChunkIndex`` que ordena los fragmentos por la métrica configurada (coseno)."""

    def __init__(
        self, path: Path | None = None, metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC
    ) -> None:
        self._path = path
        self._metric = _supported_metric(metric)
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._signature: _Signature | None = None
        self._lock = threading.Lock()
        if path is not None:
            with self._lock:
                self._load()

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunks = list(chunks)
        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("cada fragmento necesita exactamente un vector")

        with self._lock:
            self._chunks = chunks
            self._matrix = _normalize(matrix) if chunks else None
            self._save()

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        with self._lock:
            if self._path is not None and _file_signature(self._path) != self._signature:
                self._load()
            chunks = self._chunks
            matrix = self._matrix

        if not chunks or matrix is None or limit <= 0:
            return []

        query = np.asarray(vector, dtype=float)
        if query.ndim != 1:
            raise ValueError("el vector debe ser de una dimensión")
        if query.shape[0] != matrix.shape[1]:
            raise ValueError("la dimensión del vector no coincide con la del índice")

        norm = np.linalg.norm(query)
        if norm == 0:
            return []

        scores = matrix @ (query / norm)
        best = np.argsort(scores)[::-1][:limit]
        return [RetrievedChunk(chunk=chunks[i], score=float(scores[i])) for i in best]

    def ping(self) -> None:
        """Comprueba que el índice en disco existe y se puede cargar."""
        if self._path is None:
            return
        with self._lock:
            signature = _file_signature(self._path)
            if signature is None:
                raise ValueError("el índice numpy no está disponible")
            if signature != self._signature:
                self._load()

    def close(self) -> None:
        """Sin recursos externos que liberar: el índice vive en memoria o en disco."""
        return

    def _load(self) -> None:
        assert self._path is not None
        signature = _file_signature(self._path)
        if signature is None:
            self._chunks = []
            self._matrix = None
            self._signature = None
            return

        self._matrix = np.load(self._path / _MATRIX_FILE)
        rows = json.loads((self._path / _CHUNKS_FILE).read_text(encoding="utf-8"))
        self._chunks = [chunk_from_record(row) for row in rows]
        self._signature = signature

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.mkdir(parents=True, exist_ok=True)
        np.save(self._path / _MATRIX_FILE, self._matrix)
        rows = [chunk_to_record(chunk) for chunk in self._chunks]
        (self._path / _CHUNKS_FILE).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._signature = _file_signature(self._path)


_Signature = tuple[tuple[int, int], tuple[int, int]]


def _supported_metric(metric: SimilarityMetric) -> SimilarityMetric:
    """Valida la métrica; hoy el índice solo implementa coseno."""
    if metric == SimilarityMetric.COSINE:
        return metric
    name = metric.value if isinstance(metric, SimilarityMetric) else metric
    raise ValueError(
        f"métrica no soportada por el índice numpy: {name!r}; "
        f"soportadas: {SimilarityMetric.COSINE.value}"
    )


def _file_signature(path: Path) -> _Signature | None:
    """Firma ``(mtime_ns, tamaño)`` de los dos archivos del índice en disco."""
    files = (path / _MATRIX_FILE, path / _CHUNKS_FILE)
    if any(not file.exists() for file in files):
        return None
    first, second = (file.stat() for file in files)
    return (first.st_mtime_ns, first.st_size), (second.st_mtime_ns, second.st_size)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
