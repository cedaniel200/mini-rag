"""Puertos de los que depende la aplicación.

Cada puerto es un contrato pequeño. Los adaptadores (proveedor de modelos,
 índice en memoria, lectura de archivos) viven en ``infrastructure`` y se pueden cambiar
sin tocar el caso de uso.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Protocol

from mini_rag.domain.models import Block, Chunk, EmbeddingInput, IndexRecord, RetrievedChunk


class DocumentExtractor(Protocol):
    """Conoce un documento (nombre y huella) y lo extrae en bloques."""

    def name(self) -> str:
        """Devuelve el nombre del documento: el origen de sus fragmentos."""
        ...

    def digest(self) -> str:
        """Devuelve un hash estable del contenido actual del documento."""
        ...

    def extract(self) -> Sequence[Block]:
        """Devuelve el documento dividido en bloques normalizados."""
        ...


class Chunker(Protocol):
    """Convierte los bloques de un documento en fragmentos."""

    def fingerprint(self) -> str:
        """Identifica la estrategia y su configuración para el manifiesto."""
        ...

    def chunk(self, source: str, blocks: Sequence[Block]) -> Sequence[Chunk]:
        """Devuelve los fragmentos listos para vectorizar."""
        ...


class Embedder(Protocol):
    """Convierte contenido en vectores, distinguiendo consulta y documentos."""

    def embed_documents(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Devuelve un vector por cada documento (fragmento) de entrada."""
        ...

    def embed_query(self, input: EmbeddingInput) -> list[float]:
        """Devuelve el vector de una consulta."""
        ...


class EmbeddingCache(Protocol):
    """Guarda vectores ya calculados para no volver a pedirlos al proveedor."""

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Sequence[float]]:
        """Devuelve solo los vectores presentes para estas claves."""
        ...

    def put_many(self, entries: Mapping[str, Sequence[float]]) -> None:
        """Guarda o reemplaza los vectores de estas claves."""
        ...


class ChunkIndex(Protocol):
    """Guarda los vectores y devuelve los fragmentos más cercanos."""

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Reemplaza el contenido del índice con estos fragmentos."""
        ...

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        """Devuelve como máximo ``limit`` fragmentos, el mejor primero."""
        ...

    def ping(self) -> None:
        """Comprueba que el índice responde, para readiness."""
        ...

    def close(self) -> None:
        """Libera conexiones y recursos del índice."""
        ...


class IndexManifest(Protocol):
    """Recuerda qué documentos y qué modelo generaron el índice."""

    def load(self) -> IndexRecord | None:
        """Devuelve el registro guardado, o ``None`` si todavía no hay índice."""
        ...

    def save(self, record: IndexRecord) -> None:
        """Guarda el registro del índice recién construido."""
        ...


class LanguageModel(Protocol):
    """Genera la respuesta final a partir de un prompt."""

    def complete(self, prompt: str) -> str:
        """Devuelve la salida completa del modelo para el prompt dado."""
        ...

    def stream(self, prompt: str) -> Iterator[str]:
        """Devuelve la salida del modelo en fragmentos de texto, en orden."""
        ...


class ApiKeyVerifier(Protocol):
    """Comprueba si un token de acceso es válido."""

    def verify(self, token: str) -> bool:
        """Devuelve ``True`` si el token corresponde a una credencial válida."""
        ...
