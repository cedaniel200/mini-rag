"""Estructuras de datos del núcleo.

Son datos planos: sin red, sin almacenamiento, sin framework.
Mantenerlos aquí permite probar el resto de la app sin E/S.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum

_EMPTY = "no puede estar vacío"
EMBEDDING_INPUT_SCHEMA = "parts-v1"


class SimilarityMetric(StrEnum):
    """Métrica con la que se compara la similitud entre vectores."""

    COSINE = "cosine"

    @classmethod
    def parse(cls, value: str) -> SimilarityMetric:
        """Normaliza y valida una métrica; lista las soportadas si no lo es."""
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError:
            supported = ", ".join(item.value for item in cls)
            raise ValueError(
                f"métrica de similitud no soportada: {value!r}; soportadas: {supported}"
            ) from None


DEFAULT_SIMILARITY_METRIC = SimilarityMetric.COSINE


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    """Proveedor, modelo, capacidades y métrica del espacio de embeddings."""

    provider: str
    model: str
    modalities: tuple[str, ...] = ("text",)
    input_schema: str = EMBEDDING_INPUT_SCHEMA
    metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError(f"el proveedor {_EMPTY}")
        if not self.model.strip():
            raise ValueError(f"el modelo {_EMPTY}")
        if not self.modalities or not all(modality.strip() for modality in self.modalities):
            raise ValueError("las modalidades no pueden estar vacías")
        if not self.input_schema.strip():
            raise ValueError(f"el esquema de entrada {_EMPTY}")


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
    ingestion_pipeline: tuple[IngestionStep, ...] = ()


@dataclass(frozen=True, slots=True)
class MediaRef:
    """Referencia a un contenido no textual (imagen, audio...), sin sus bytes."""

    kind: str
    mime_type: str
    digest: str
    name: str = ""

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError(f"el tipo de media {_EMPTY}")
        if not self.mime_type.strip():
            raise ValueError(f"el tipo MIME {_EMPTY}")
        if not self.digest.strip():
            raise ValueError(f"el hash de la media {_EMPTY}")


@dataclass(frozen=True, slots=True)
class ContentPart:
    """Una parte de un fragmento: texto o una referencia a media."""

    text: str | None = None
    media: MediaRef | None = None

    def __post_init__(self) -> None:
        if (self.text is None) == (self.media is None):
            raise ValueError("una parte debe tener texto o media, no las dos")
        if self.text is not None and not self.text.strip():
            raise ValueError(f"el texto {_EMPTY}")

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(text=text)

    @classmethod
    def from_media(cls, media: MediaRef) -> ContentPart:
        return cls(media=media)


@dataclass(frozen=True, slots=True)
class Block:
    """Una unidad extraída de un documento, antes de trocear."""

    section: str
    parts: tuple[ContentPart, ...]
    page: int | None = None

    def __post_init__(self) -> None:
        if not self.section.strip():
            raise ValueError(f"la sección {_EMPTY}")
        if not self.parts:
            raise ValueError("el bloque no tiene contenido")
        if self.page is not None and self.page < 1:
            raise ValueError("la página debe ser al menos 1")

    @classmethod
    def from_text(cls, section: str, text: str, page: int | None = None) -> Block:
        """Crea un bloque de una sola parte de texto."""
        return cls(section=section, parts=(ContentPart(text=text),), page=page)

    @property
    def text(self) -> str:
        return "\n\n".join(part.text for part in self.parts if part.text is not None)

    @property
    def media(self) -> tuple[MediaRef, ...]:
        return tuple(part.media for part in self.parts if part.media is not None)


@dataclass(frozen=True, slots=True)
class IngestionStep:
    """Un paso del pipeline de ingesta que condiciona el índice."""

    name: str
    fingerprint: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(f"el nombre del paso {_EMPTY}")
        if not self.fingerprint.strip():
            raise ValueError(f"la huella del paso {_EMPTY}")


@dataclass(frozen=True, slots=True)
class Chunk:
    """Un fragmento de un documento: partes de contenido y su localización.

    El ``id`` se deriva del contenido completo (origen, sección, página y
    partes): el mismo contenido, en la misma localización, produce siempre el
    mismo identificador. Eso hace que reindexar sea idempotente y que dos
    documentos distintos no colisionen.
    """

    source: str
    section: str
    parts: tuple[ContentPart, ...]
    page: int | None = None
    id: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError(f"el origen {_EMPTY}")
        if not self.section.strip():
            raise ValueError(f"la sección {_EMPTY}")
        if not self.parts:
            raise ValueError("el fragmento no tiene contenido")
        if self.page is not None and self.page < 1:
            raise ValueError("la página debe ser al menos 1")
        object.__setattr__(self, "id", _chunk_id(self.source, self.section, self.page, self.parts))

    @classmethod
    def from_text(cls, source: str, section: str, text: str, page: int | None = None) -> Chunk:
        """Crea un fragmento de una sola parte de texto."""
        return cls(source=source, section=section, parts=(ContentPart(text=text),), page=page)

    @property
    def text(self) -> str:
        """Texto del fragmento, en el orden de sus partes."""
        return "\n\n".join(part.text for part in self.parts if part.text is not None)

    @property
    def media(self) -> tuple[MediaRef, ...]:
        """Referencias de media del fragmento, en el orden de sus partes."""
        return tuple(part.media for part in self.parts if part.media is not None)


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    """Contenido que se envía a un modelo de embeddings: partes de texto o media."""

    parts: tuple[ContentPart, ...]

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("la entrada de embeddings no tiene contenido")

    @classmethod
    def from_text(cls, text: str) -> EmbeddingInput:
        return cls(parts=(ContentPart.from_text(text),))

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> EmbeddingInput:
        return cls(parts=chunk.parts)

    @property
    def text(self) -> str:
        return "\n\n".join(part.text for part in self.parts if part.text is not None)

    @property
    def media(self) -> tuple[MediaRef, ...]:
        return tuple(part.media for part in self.parts if part.media is not None)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Un fragmento devuelto por el índice, con su puntuación.

    ``score`` sigue el contrato «mayor es mejor». Con la métrica ``cosine``
    es la similitud de coseno. La escala depende de la métrica y las
    puntuaciones no son comparables entre métricas.
    """

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    """Un fragmento del que salió la respuesta, con su localización y puntuación."""

    chunk_id: str
    source: str
    section: str
    text: str
    score: float
    page: int | None = None
    media: tuple[MediaRef, ...] = ()

    @classmethod
    def from_retrieved(cls, retrieved: RetrievedChunk) -> Citation:
        """Copia los datos de un fragmento recuperado."""
        chunk = retrieved.chunk
        return cls(
            chunk_id=chunk.id,
            source=chunk.source,
            section=chunk.section,
            text=chunk.text,
            score=retrieved.score,
            page=chunk.page,
            media=chunk.media,
        )


@dataclass(frozen=True, slots=True)
class Answer:
    """La respuesta final y las citas de las que se construyó."""

    text: str
    citations: tuple[Citation, ...] = ()

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError(f"el texto {_EMPTY}")


def _chunk_id(source: str, section: str, page: int | None, parts: tuple[ContentPart, ...]) -> str:
    payload = {
        "source": source,
        "section": section,
        "page": page,
        "parts": [_part_descriptor(part) for part in parts],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _part_descriptor(part: ContentPart) -> dict[str, object]:
    if part.text is not None:
        return {"text": part.text}
    assert part.media is not None
    return {
        "media": {
            "kind": part.media.kind,
            "mime_type": part.media.mime_type,
            "digest": part.media.digest,
            "name": part.media.name,
        }
    }
