"""Índice vectorial sobre Qdrant (modo local o servidor)."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

try:
    from qdrant_client import QdrantClient, models
except ImportError as error:
    raise ImportError(
        "Qdrant no está instalado. Instálalo con `uv sync --extra qdrant`."
    ) from error

from mini_rag.domain.models import Chunk, RetrievedChunk
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record

DEFAULT_QDRANT_COLLECTION = "mini_rag"
DEFAULT_QDRANT_PATH = "qdrant-data"


@dataclass(frozen=True, slots=True)
class QdrantIndexConfig:
    """Conexión a Qdrant: servidor (url) o modo local (path)."""

    collection: str = DEFAULT_QDRANT_COLLECTION
    path: Path | None = None
    url: str | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not self.collection.strip():
            raise ValueError("la colección de Qdrant no puede estar vacía")
        if bool(self.url) == bool(self.path):
            raise ValueError("Qdrant necesita una URL o una ruta local, no ambas")

    @classmethod
    def from_env(cls) -> QdrantIndexConfig:
        url = _env("MINI_RAG_QDRANT_URL")
        api_key = _env("MINI_RAG_QDRANT_API_KEY")
        collection = _env("MINI_RAG_QDRANT_COLLECTION") or DEFAULT_QDRANT_COLLECTION
        if url:
            return cls(collection=collection, url=url, api_key=api_key)
        path = Path(_env("MINI_RAG_QDRANT_PATH") or DEFAULT_QDRANT_PATH)
        return cls(collection=collection, path=path)

    def fingerprint(self) -> str:
        location = self.url or str(self.path)
        return f"qdrant:{location}:{self.collection}"


def config_from_env() -> QdrantIndexConfig:
    return QdrantIndexConfig.from_env()


def create_index(config: QdrantIndexConfig) -> ChunkIndex:
    if config.url:
        client = QdrantClient(url=config.url, api_key=config.api_key)
        return QdrantIndex(client, collection=config.collection, serialize=False)
    client = QdrantClient(
        path=str(config.path),
        force_disable_check_same_thread=True,
    )
    return QdrantIndex(client, collection=config.collection)


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


class QdrantIndex:
    """``ChunkIndex`` que delega en Qdrant con similitud de coseno."""

    def __init__(
        self, client: QdrantClient, collection: str = "mini_rag", serialize: bool = True
    ) -> None:
        self._client = client
        self._collection = collection
        self._lock = threading.Lock() if serialize else None

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunk_list = list(chunks)
        vector_list = [[float(value) for value in vector] for vector in vectors]
        if len(chunk_list) != len(vector_list):
            raise ValueError("cada fragmento necesita exactamente un vector")
        if not chunk_list:
            with self._lock or nullcontext():
                self._delete_collection()
            return
        dimension = len(vector_list[0])
        if dimension == 0 or any(len(vector) != dimension for vector in vector_list):
            raise ValueError("todos los vectores deben tener la misma dimensión")

        with self._lock or nullcontext():
            self._delete_collection()
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
            points = [
                models.PointStruct(
                    id=_point_id(chunk.id),
                    vector=vector,
                    payload=chunk_to_record(chunk),
                )
                for chunk, vector in zip(chunk_list, vector_list, strict=True)
            ]
            self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        with self._lock or nullcontext():
            if limit <= 0 or not self._client.collection_exists(self._collection):
                return []
            query = [float(value) for value in vector]
            info = self._client.get_collection(self._collection)
            size = info.config.params.vectors.size  # type: ignore[union-attr]
            if len(query) != size:
                raise ValueError("la dimensión del vector no coincide con la del índice")
            if not any(query):
                return []

            response = self._client.query_points(
                collection_name=self._collection,
                query=query,
                limit=limit,
                with_payload=True,
            )
            return [_retrieved(point) for point in response.points]

    def ping(self) -> None:
        """Comprueba que Qdrant responde listando las colecciones."""
        with self._lock or nullcontext():
            self._client.get_collections()

    def close(self) -> None:
        """Libera la conexión (útil en modo local de Qdrant)."""
        with self._lock or nullcontext():
            self._client.close()

    def _delete_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)


def _point_id(chunk_id: str) -> str:
    """UUID determinista a partir del id del fragmento."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mini-rag/chunk/{chunk_id}"))


def _retrieved(point: models.ScoredPoint) -> RetrievedChunk:
    if point.payload is None:
        raise ValueError("el punto de Qdrant no tiene payload de fragmento")
    return RetrievedChunk(chunk=chunk_from_record(point.payload), score=float(point.score))
