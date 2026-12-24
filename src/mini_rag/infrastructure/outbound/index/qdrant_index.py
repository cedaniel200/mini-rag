"""Índice vectorial sobre Qdrant (modo local o servidor)."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

try:
    from qdrant_client import QdrantClient, models
    from qdrant_client.http.exceptions import UnexpectedResponse
except ImportError as error:
    raise ImportError(
        "Qdrant no está instalado. Instálalo con `uv sync --extra qdrant`."
    ) from error

from mini_rag.domain.models import (
    DEFAULT_SIMILARITY_METRIC,
    Chunk,
    RetrievedChunk,
    SimilarityMetric,
)
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record
from mini_rag.infrastructure.outbound.index.config import similarity_metric_from_env

DEFAULT_QDRANT_COLLECTION = "mini_rag"
DEFAULT_QDRANT_PATH = "qdrant-data"
_DIMENSION_ERROR = "la dimensión del vector no coincide con la del índice"
_LOGGER = logging.getLogger("mini_rag.qdrant")


@dataclass(frozen=True, slots=True)
class QdrantIndexConfig:
    """Conexión a Qdrant: servidor (url) o modo local (path)."""

    collection: str = DEFAULT_QDRANT_COLLECTION
    path: Path | None = None
    url: str | None = None
    api_key: str | None = None
    metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC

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
        metric = similarity_metric_from_env()
        if url:
            return cls(collection=collection, url=url, api_key=api_key, metric=metric)
        path = Path(_env("MINI_RAG_QDRANT_PATH") or DEFAULT_QDRANT_PATH)
        return cls(collection=collection, path=path, metric=metric)

    def fingerprint(self) -> str:
        location = self.url or str(self.path)
        return f"qdrant:{location}:{self.collection}"


def config_from_env() -> QdrantIndexConfig:
    return QdrantIndexConfig.from_env()


def create_index(config: QdrantIndexConfig) -> ChunkIndex:
    if config.url:
        client = QdrantClient(url=config.url, api_key=config.api_key)
        return QdrantIndex(
            client, collection=config.collection, serialize=False, metric=config.metric
        )
    client = QdrantClient(
        path=str(config.path),
        force_disable_check_same_thread=True,
    )
    return QdrantIndex(client, collection=config.collection, metric=config.metric)


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


class QdrantIndex:
    """``ChunkIndex`` que delega en Qdrant con la métrica configurada (coseno).

    El nombre lógico de ``collection`` es un alias que apunta a una colección
    física versionada (``<collection>__<id>``). Reemplazar el índice crea una
    colección nueva, inserta los puntos y cambia el alias de forma atómica; las
    colecciones antiguas se borran después. Si existe una colección real con el
    nombre lógico (instalación anterior a los alias), se migra en el siguiente
    ``replace`` eliminándola justo antes de crear el alias.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection: str = "mini_rag",
        serialize: bool = True,
        metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC,
    ) -> None:
        self._client = client
        self._collection = collection
        self._collection_prefix = f"{collection}__"
        self._lock = threading.Lock() if serialize else None
        self._metric = metric

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunk_list = list(chunks)
        vector_list = [[float(value) for value in vector] for vector in vectors]
        if len(chunk_list) != len(vector_list):
            raise ValueError("cada fragmento necesita exactamente un vector")
        dimension = len(vector_list[0]) if vector_list else 0
        if chunk_list and (
            dimension == 0 or any(len(vector) != dimension for vector in vector_list)
        ):
            raise ValueError("todos los vectores deben tener la misma dimensión")
        distance = _distance_for(self._metric)

        with self._lock or nullcontext():
            if not chunk_list:
                self._delete_alias()
                self._delete_matching_collections(keep=None)
                return

            new_collection = f"{self._collection_prefix}{uuid.uuid4().hex[:12]}"
            try:
                self._client.create_collection(
                    collection_name=new_collection,
                    vectors_config=models.VectorParams(size=dimension, distance=distance),
                )
                points = [
                    models.PointStruct(
                        id=_point_id(chunk.id),
                        vector=vector,
                        payload=chunk_to_record(chunk),
                    )
                    for chunk, vector in zip(chunk_list, vector_list, strict=True)
                ]
                self._client.upsert(collection_name=new_collection, points=points, wait=True)
                self._delete_legacy_collection()
                self._switch_alias(new_collection)
            except Exception:
                self._discard_collection(new_collection)
                raise
            self._delete_matching_collections(keep=new_collection, best_effort=True)

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        with self._lock or nullcontext():
            if limit <= 0:
                return []
            query = [float(value) for value in vector]
            if not any(query):
                return []
            try:
                response = self._client.query_points(
                    collection_name=self._collection,
                    query=query,
                    limit=limit,
                    with_payload=True,
                )
            except (UnexpectedResponse, ValueError) as error:
                if _is_missing_collection(error):
                    return []
                if _is_dimension_error(error):
                    raise ValueError(_DIMENSION_ERROR) from error
                raise
            return [_retrieved(point) for point in response.points]

    def ping(self) -> None:
        """Comprueba que Qdrant responde listando las colecciones."""
        with self._lock or nullcontext():
            self._client.get_collections()

    def close(self) -> None:
        """Libera la conexión (útil en modo local de Qdrant)."""
        with self._lock or nullcontext():
            self._client.close()

    def _switch_alias(self, collection_name: str) -> None:
        aliases = {alias.alias_name for alias in self._client.get_aliases().aliases}
        operations: list[models.AliasOperations] = []
        if self._collection in aliases:
            operations.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=self._collection)
                )
            )
        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=collection_name,
                    alias_name=self._collection,
                )
            )
        )
        self._client.update_collection_aliases(operations)

    def _delete_alias(self) -> None:
        aliases = {alias.alias_name for alias in self._client.get_aliases().aliases}
        if self._collection in aliases:
            self._client.update_collection_aliases(
                [
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=self._collection)
                    )
                ]
            )

    def _delete_legacy_collection(self) -> None:
        """Elimina una colección real con el nombre lógico antes de usar el alias."""
        if self._collection in self._physical_collection_names():
            self._client.delete_collection(self._collection)

    def _delete_matching_collections(self, keep: str | None, best_effort: bool = False) -> None:
        for name in self._physical_collection_names():
            if name == keep:
                continue
            if name != self._collection and not name.startswith(self._collection_prefix):
                continue
            try:
                self._client.delete_collection(name)
            except Exception as error:
                if not best_effort:
                    raise
                _LOGGER.warning("no se pudo borrar la colección antigua %s: %s", name, error)

    def _physical_collection_names(self) -> list[str]:
        return [collection.name for collection in self._client.get_collections().collections]

    def _discard_collection(self, collection_name: str) -> None:
        try:
            if collection_name in self._physical_collection_names():
                self._client.delete_collection(collection_name)
        except Exception as error:
            _LOGGER.warning("no se pudo limpiar la colección %s: %s", collection_name, error)


def _distance_for(metric: SimilarityMetric) -> models.Distance:
    """Traduce la métrica de dominio a la distancia de Qdrant."""
    if metric == SimilarityMetric.COSINE:
        return models.Distance.COSINE
    name = metric.value if isinstance(metric, SimilarityMetric) else metric
    raise ValueError(
        f"métrica no soportada por el índice qdrant: {name!r}; "
        f"soportadas: {SimilarityMetric.COSINE.value}"
    )


def _is_missing_collection(error: Exception) -> bool:
    if isinstance(error, UnexpectedResponse) and error.status_code == 404:
        return True
    message = str(error).lower()
    return "collection" in message and "not found" in message


def _is_dimension_error(error: Exception) -> bool:
    message = str(error).lower()
    return "dimension" in message or "not aligned" in message


def _point_id(chunk_id: str) -> str:
    """UUID determinista a partir del id del fragmento."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mini-rag/chunk/{chunk_id}"))


def _retrieved(point: models.ScoredPoint) -> RetrievedChunk:
    if point.payload is None:
        raise ValueError("el punto de Qdrant no tiene payload de fragmento")
    return RetrievedChunk(chunk=chunk_from_record(point.payload), score=float(point.score))
