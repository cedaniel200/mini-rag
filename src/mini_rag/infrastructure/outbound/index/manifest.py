"""Manifiesto del índice: qué documentos y qué modelo están indexados."""

from __future__ import annotations

import json
from pathlib import Path

from mini_rag.domain.models import (
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
    SimilarityMetric,
)

_MANIFEST_FILE = "manifest.json"
SCHEMA_VERSION = 5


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
            "schema_version": SCHEMA_VERSION,
            "embedding": {
                "provider": record.embedding.provider,
                "model": record.embedding.model,
                "dimension": record.dimension,
                "modalities": list(record.embedding.modalities),
                "input_schema": record.embedding.input_schema,
                "metric": record.embedding.metric.value,
            },
            "documents": [
                {"source": document.source, "digest": document.digest}
                for document in record.documents
            ],
            "ingestion_pipeline": [
                {"name": step.name, "fingerprint": step.fingerprint}
                for step in record.ingestion_pipeline
            ],
        }
        self._file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _record_from(data: object) -> IndexRecord:
    """Convierte el JSON guardado; falla si es un manifiesto antiguo o roto."""
    if not isinstance(data, dict):
        raise ValueError("el manifiesto no es un objeto")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("el manifiesto es de otro esquema")
    embedding = data["embedding"]
    documents = data["documents"]
    steps = data["ingestion_pipeline"]
    if (
        not isinstance(embedding, dict)
        or not isinstance(documents, list)
        or not isinstance(steps, list)
    ):
        raise ValueError("el manifiesto no tiene la forma esperada")
    return IndexRecord(
        embedding=EmbeddingIdentity(
            provider=str(embedding["provider"]),
            model=str(embedding["model"]),
            modalities=tuple(str(item) for item in embedding["modalities"]),
            input_schema=str(embedding["input_schema"]),
            metric=SimilarityMetric.parse(str(embedding["metric"])),
        ),
        dimension=int(embedding["dimension"]),
        documents=tuple(
            IndexedDocument(source=str(document["source"]), digest=str(document["digest"]))
            for document in documents
        ),
        ingestion_pipeline=tuple(
            IngestionStep(name=str(step["name"]), fingerprint=str(step["fingerprint"]))
            for step in steps
        ),
    )
