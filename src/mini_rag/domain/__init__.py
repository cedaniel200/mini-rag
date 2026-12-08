"""Capa de dominio: los datos y las reglas del RAG, sin dependencias externas."""

from mini_rag.domain.models import Answer, Chunk, RetrievedChunk

__all__ = ["Answer", "Chunk", "RetrievedChunk"]
