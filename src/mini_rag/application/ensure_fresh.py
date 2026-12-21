"""Caso de uso: comprobar que el índice corresponde al documento y al modelo."""

from __future__ import annotations

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import EmbeddingIdentity
from mini_rag.domain.ports import DocumentSource, IndexManifest


class EnsureIndexFresh:
    """Impide responder con un índice de otro documento o de otro modelo."""

    def __init__(
        self,
        source: DocumentSource,
        manifest: IndexManifest,
        embedding: EmbeddingIdentity,
    ) -> None:
        self._source = source
        self._manifest = manifest
        self._embedding = embedding

    def __call__(self) -> None:
        record = self._manifest.load()
        if record is None:
            raise StaleIndexError("el índice no corresponde al documento actual")
        if record.embedding != self._embedding:
            raise StaleIndexError(
                "el índice se construyó con otro modelo de embeddings: "
                f"{record.embedding.provider}/{record.embedding.model}; "
                f"el actual es {self._embedding.provider}/{self._embedding.model}"
            )
        source = self._source.name()
        digest = self._source.digest()
        if not any(doc.source == source and doc.digest == digest for doc in record.documents):
            raise StaleIndexError("el índice no corresponde al documento actual")
