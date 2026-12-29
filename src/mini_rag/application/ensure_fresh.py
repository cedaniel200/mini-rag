"""Caso de uso: comprobar que el índice corresponde a los documentos y al modelo."""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import EmbeddingIdentity, IndexedDocument, IngestionStep
from mini_rag.domain.ports import DocumentExtractor, IndexManifest


class EnsureIndexFresh:
    """Impide responder con un índice de otros documentos, modelo o pipeline."""

    def __init__(
        self,
        sources: Sequence[DocumentExtractor],
        manifest: IndexManifest,
        embedding: EmbeddingIdentity,
        ingestion_pipeline: Sequence[IngestionStep] = (),
    ) -> None:
        if not sources:
            raise ValueError("se necesita al menos un documento")
        self._sources = tuple(sources)
        self._manifest = manifest
        self._embedding = embedding
        self._ingestion_pipeline = tuple(ingestion_pipeline)

    def __call__(self) -> None:
        record = self._manifest.load()
        if record is None:
            raise StaleIndexError("el índice no corresponde a los documentos configurados")
        if record.embedding != self._embedding:
            raise StaleIndexError(
                "el índice se construyó con otro modelo de embeddings: "
                f"{record.embedding.provider}/{record.embedding.model}; "
                f"el actual es {self._embedding.provider}/{self._embedding.model}"
            )
        if record.ingestion_pipeline != self._ingestion_pipeline:
            raise StaleIndexError("el índice se construyó con otra configuración de ingesta")
        expected = {
            IndexedDocument(source=source.name(), digest=source.digest())
            for source in self._sources
        }
        if set(record.documents) != expected:
            raise StaleIndexError("el índice no corresponde a los documentos configurados")
