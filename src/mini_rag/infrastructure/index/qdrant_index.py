"""Índice vectorial sobre Qdrant (modo local o servidor)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from mini_rag.domain.models import Chunk, RetrievedChunk
from mini_rag.infrastructure.index.codec import chunk_from_record, chunk_to_record


class QdrantIndex:
    """``ChunkIndex`` que delega en Qdrant con similitud de coseno."""

    def __init__(self, client: QdrantClient, collection: str = "mini_rag") -> None:
        self._client = client
        self._collection = collection

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunk_list = list(chunks)
        vector_list = [[float(value) for value in vector] for vector in vectors]
        if len(chunk_list) != len(vector_list):
            raise ValueError("cada fragmento necesita exactamente un vector")
        if not chunk_list:
            self._delete_collection()
            return
        dimension = len(vector_list[0])
        if dimension == 0 or any(len(vector) != dimension for vector in vector_list):
            raise ValueError("todos los vectores deben tener la misma dimensión")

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

    def close(self) -> None:
        """Libera la conexión (útil en modo local de Qdrant)."""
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
