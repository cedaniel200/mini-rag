"""Puertos de los que depende la aplicación.

Cada puerto es un contrato pequeño. Los adaptadores (NVIDIA, índice en
memoria, lectura de archivos) viven en ``infrastructure`` y se pueden cambiar
sin tocar el caso de uso.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mini_rag.domain.models import Chunk, RetrievedChunk


class DocumentSource(Protocol):
    """Carga los fragmentos del documento fuente."""

    def load(self) -> Sequence[Chunk]:
        """Devuelve el documento dividido en fragmentos."""
        ...


class Embedder(Protocol):
    """Convierte textos en vectores."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Devuelve un vector por cada texto de entrada."""
        ...


class ChunkIndex(Protocol):
    """Guarda los vectores y devuelve los fragmentos más cercanos."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Indexa los fragmentos con sus vectores."""
        ...

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        """Devuelve como máximo ``limit`` fragmentos, el mejor primero."""
        ...


class LanguageModel(Protocol):
    """Genera la respuesta final a partir de un prompt."""

    def complete(self, prompt: str) -> str:
        """Devuelve la salida del modelo para el prompt dado."""
        ...
