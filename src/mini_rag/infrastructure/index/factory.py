"""Fábrica del índice vectorial según la configuración."""

from __future__ import annotations

from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.index.config import IndexConfig, QdrantIndexConfig
from mini_rag.infrastructure.index.numpy_index import NumpyIndex

_BACKENDS = ("numpy", "qdrant")


def build_index(config: IndexConfig) -> ChunkIndex:
    """Construye el backend configurado; falla claro si no existe."""
    if config.backend == "numpy":
        return NumpyIndex(config.numpy.path)
    if config.backend == "qdrant":
        return _qdrant_index(config.qdrant)
    known = ", ".join(_BACKENDS)
    raise ValueError(f"backend de índice desconocido: {config.backend!r}. Conocidos: {known}")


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
