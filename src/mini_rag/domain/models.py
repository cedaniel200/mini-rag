"""Estructuras de datos del núcleo.

Son datos planos: sin red, sin almacenamiento, sin framework.
Mantenerlos aquí permite probar el resto de la app sin E/S.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

_EMPTY = "no puede estar vacío"


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    """Proveedor y modelo de embeddings que generan los vectores del índice."""

    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """Un documento indexado: su origen y el hash de la versión indexada."""

    source: str
    digest: str


@dataclass(frozen=True, slots=True)
class IndexRecord:
    """Lo que el manifiesto recuerda del índice guardado."""

    embedding: EmbeddingIdentity
    dimension: int
    documents: tuple[IndexedDocument, ...] = ()


@dataclass(frozen=True, slots=True)
class Chunk:
    """Un fragmento de un documento, listo para vectorizar.

    El ``id`` se deriva del contenido: el mismo texto, en la misma sección del
    mismo documento, produce siempre el mismo identificador. Eso hace que
    reindexar sea idempotente y que dos documentos distintos no colisionen.
    """

    source: str
    section: str
    text: str
    id: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError(f"el origen {_EMPTY}")
        if not self.section.strip():
            raise ValueError(f"la sección {_EMPTY}")
        if not self.text.strip():
            raise ValueError(f"el texto {_EMPTY}")
        object.__setattr__(self, "id", _chunk_id(self.source, self.section, self.text))


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Un fragmento devuelto por el índice, con su puntuación."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    """Un fragmento del que salió la respuesta, con su puntuación.

    Reúne el identificador del fragmento, la sección, el texto y la similitud
    de coseno que devolvió el índice.
    """

    chunk_id: str
    section: str
    text: str
    score: float

    @classmethod
    def from_retrieved(cls, retrieved: RetrievedChunk) -> Citation:
        """Copia los datos de un fragmento recuperado."""
        return cls(
            chunk_id=retrieved.chunk.id,
            section=retrieved.chunk.section,
            text=retrieved.chunk.text,
            score=retrieved.score,
        )


@dataclass(frozen=True, slots=True)
class Answer:
    """La respuesta final y las citas de las que se construyó."""

    text: str
    citations: tuple[Citation, ...] = ()

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError(f"el texto {_EMPTY}")


def _chunk_id(source: str, section: str, text: str) -> str:
    raw = f"{source}\n{section}\n{text}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]
