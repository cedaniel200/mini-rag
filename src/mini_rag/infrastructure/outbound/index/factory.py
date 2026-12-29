"""Fábrica del vector store según la configuración."""

from __future__ import annotations

from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.config import VectorStoreConfig
from mini_rag.infrastructure.outbound.index.registry import build_store


def build_vector_store(config: VectorStoreConfig) -> ChunkIndex:
    """Construye el vector store configurado; falla claro si no existe."""
    return build_store(config.store)
