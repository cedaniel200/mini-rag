"""Caso de uso: indexar el documento.

Es idempotente: si el documento y el modelo de embeddings no cambiaron desde
la última ingesta, no vuelve a llamar al modelo.
"""

from __future__ import annotations

from mini_rag.domain.models import EmbeddingIdentity, IndexedDocument, IndexRecord
from mini_rag.domain.ports import ChunkIndex, DocumentSource, Embedder, IndexManifest


class IngestDocument:
    """Lee el documento, lo vectoriza y reemplaza el índice."""

    def __init__(
        self,
        source: DocumentSource,
        embedder: Embedder,
        index: ChunkIndex,
        manifest: IndexManifest,
        embedding: EmbeddingIdentity,
    ) -> None:
        self._source = source
        self._embedder = embedder
        self._index = index
        self._manifest = manifest
        self._embedding = embedding

    def __call__(self) -> int:
        digest = self._source.digest()
        source = self._source.name()
        current = self._manifest.load()
        if current is not None and current.embedding == self._embedding:
            if any(doc.source == source and doc.digest == digest for doc in current.documents):
                return 0

        chunks = self._source.load()
        if not chunks:
            raise ValueError("el documento no tiene secciones para indexar")

        vectors = self._embedder.embed([chunk.text for chunk in chunks], input_type="passage")
        self._index.replace(chunks, vectors)
        self._manifest.save(
            IndexRecord(
                embedding=self._embedding,
                dimension=len(vectors[0]),
                documents=(IndexedDocument(source=source, digest=digest),),
            )
        )
        return len(chunks)
