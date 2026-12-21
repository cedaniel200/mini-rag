"""Caso de uso: comprobar que el índice corresponde a los documentos y al modelo."""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import EmbeddingIdentity, IndexedDocument, PipelineStep
from mini_rag.domain.ports import DocumentExtractor, IndexManifest


class EnsureIndexFresh:
    """Impide responder con un índice de otros documentos, modelo o pipeline."""

    def __init__(
        self,
        sources: Sequence[DocumentExtractor],
        manifest: IndexManifest,
        embedding: EmbeddingIdentity,
        pipeline: Sequence[PipelineStep] = (),
    ) -> None:
        if not sources:
            raise ValueError("se necesita al menos un documento")
        self._sources = tuple(sources)
        self._manifest = manifest
        self._embedding = embedding
        self._pipeline = tuple(pipeline)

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
        if record.pipeline != self._pipeline:
            raise StaleIndexError("el índice se construyó con otra configuración del pipeline")
        expected = {
            IndexedDocument(source=source.name(), digest=source.digest())
            for source in self._sources
        }
        if set(record.documents) != expected:
            raise StaleIndexError("el índice no corresponde a los documentos configurados")
