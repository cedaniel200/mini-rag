"""Fábrica del vector store según la configuración."""

from __future__ import annotations

from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.index.config import (
    PostgresVectorStoreConfig,
    QdrantIndexConfig,
    VectorStoreConfig,
)
from mini_rag.infrastructure.index.numpy_index import NumpyIndex

_STORES = ("numpy", "qdrant", "postgres")


def build_vector_store(config: VectorStoreConfig) -> ChunkIndex:
    """Construye el vector store configurado; falla claro si no existe."""
    if config.store == "numpy":
        return NumpyIndex(config.numpy.path)
    if config.store == "qdrant":
        return _qdrant_index(config.qdrant)
    if config.store == "postgres":
        return _postgres_index(config.postgres)
    known = ", ".join(_STORES)
    raise ValueError(f"vector store desconocido: {config.store!r}. Conocidos: {known}")


def _qdrant_index(config: QdrantIndexConfig) -> ChunkIndex:
    try:
        from qdrant_client import QdrantClient
    except ImportError as error:
        raise ValueError(
            "Qdrant no está instalado. Instálalo con `uv sync --extra qdrant`."
        ) from error
    from mini_rag.infrastructure.index.qdrant_index import QdrantIndex

    if config.url:
        client = QdrantClient(url=config.url, api_key=config.api_key)
    else:
        client = QdrantClient(path=str(config.path))
    return QdrantIndex(client, collection=config.collection)


def _postgres_index(config: PostgresVectorStoreConfig) -> ChunkIndex:
    if not config.url:
        raise ValueError("MINI_RAG_POSTGRES_URL no está definida")
    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise ValueError(
            "PostgreSQL no está instalado. Instálalo con `uv sync --extra postgres`."
        ) from error
    from mini_rag.infrastructure.index.postgres_index import PostgresIndex

    try:
        connection = psycopg.connect(config.url, autocommit=True)
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(connection)
    except psycopg.Error as error:
        raise ValueError(f"no se pudo preparar PostgreSQL: {error}") from error
    return PostgresIndex(connection, table=config.table)
