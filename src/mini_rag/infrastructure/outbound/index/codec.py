"""Serialización de fragmentos para los vector stores.

El mismo formato de payload usan ``chunks.json`` (numpy) y el payload de Qdrant,
para que cambiar de vector store no cambie cómo se reconstruye un fragmento.
"""

from __future__ import annotations

from mini_rag.domain.models import Chunk, ContentPart, MediaRef


def chunk_to_record(chunk: Chunk) -> dict[str, object]:
    """Convierte un fragmento en datos serializables a JSON."""
    return {
        "source": chunk.source,
        "section": chunk.section,
        "page": chunk.page,
        "parts": [_part_to_record(part) for part in chunk.parts],
    }


def chunk_from_record(record: dict) -> Chunk:
    """Reconstruye un fragmento a partir de su representación serializada."""
    parts = tuple(_part_from_record(part) for part in record["parts"])
    return Chunk(
        source=record["source"],
        section=record["section"],
        parts=parts,
        page=record.get("page"),
    )


def _part_to_record(part: ContentPart) -> dict[str, object]:
    if part.text is not None:
        return {"text": part.text}
    assert part.media is not None
    return {"media": _media_to_record(part.media)}


def _media_to_record(media: MediaRef) -> dict[str, str]:
    return {
        "kind": media.kind,
        "mime_type": media.mime_type,
        "digest": media.digest,
        "name": media.name,
    }


def _part_from_record(record: dict) -> ContentPart:
    if "media" in record:
        return ContentPart.from_media(MediaRef(**record["media"]))
    return ContentPart.from_text(record["text"])
