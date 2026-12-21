"""Fábrica del vector store según la configuración."""

from __future__ import annotations

from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.index.config import QdrantIndexConfig, VectorStoreConfig
from mini_rag.infrastructure.index.numpy_index import NumpyIndex

_STORES = ("numpy", "qdrant")


def build_vector_store(config: VectorStoreConfig) -> ChunkIndex:
    """Construye el vector store configurado; falla claro si no existe."""
    if config.store == "numpy":
        return NumpyIndex(config.numpy.path)
    if config.store == "qdrant":
        return _qdrant_index(config.qdrant)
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
