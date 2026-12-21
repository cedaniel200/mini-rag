"""Manifiesto del índice: qué documentos y qué modelo están indexados."""

from __future__ import annotations

import json
from pathlib import Path

from mini_rag.domain.models import EmbeddingIdentity, IndexedDocument, IndexRecord, PipelineStep

_MANIFEST_FILE = "manifest.json"
SCHEMA = 3


class JsonManifest:
    """``IndexManifest`` guardado en un archivo junto al índice."""

    def __init__(self, path: Path) -> None:
        self._file = path / _MANIFEST_FILE

    def load(self) -> IndexRecord | None:
        if not self._file.exists():
            return None
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            return _record_from(data)
        except (KeyError, TypeError, ValueError):
            return None

    def save(self, record: IndexRecord) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "embedding": {
                "provider": record.embedding.provider,
                "model": record.embedding.model,
                "dimension": record.dimension,
            },
            "documents": [
                {"source": document.source, "digest": document.digest}
                for document in record.documents
            ],
            "pipeline": [
                {"name": step.name, "fingerprint": step.fingerprint} for step in record.pipeline
            ],
        }
        self._file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _record_from(data: object) -> IndexRecord:
    """Convierte el JSON guardado; falla si es un manifiesto antiguo o roto."""
    if not isinstance(data, dict):
        raise ValueError("el manifiesto no es un objeto")
    if data.get("schema") != SCHEMA:
        raise ValueError("el manifiesto es de otro esquema")
    embedding = data["embedding"]
    documents = data["documents"]
    pipeline = data["pipeline"]
    if (
        not isinstance(embedding, dict)
        or not isinstance(documents, list)
        or not isinstance(pipeline, list)
    ):
        raise ValueError("el manifiesto no tiene la forma esperada")
    return IndexRecord(
        embedding=EmbeddingIdentity(
            provider=str(embedding["provider"]),
            model=str(embedding["model"]),
        ),
        dimension=int(embedding["dimension"]),
        documents=tuple(
            IndexedDocument(source=str(document["source"]), digest=str(document["digest"]))
            for document in documents
        ),
        pipeline=tuple(
            PipelineStep(name=str(step["name"]), fingerprint=str(step["fingerprint"]))
            for step in pipeline
        ),
    )
