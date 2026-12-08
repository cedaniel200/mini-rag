"""Caso de uso: indexar el documento.

Es idempotente: si el documento no cambió desde la última ingesta, no vuelve a
llamar al modelo de embeddings.
"""

from __future__ import annotations

from mini_rag.domain.ports import ChunkIndex, DocumentSource, Embedder, IndexManifest


class IngestDocument:
    """Lee el documento, lo vectoriza y reemplaza el índice."""

    def __init__(
        self,
        source: DocumentSource,
        embedder: Embedder,
        index: ChunkIndex,
        manifest: IndexManifest,
    ) -> None:
        self._source = source
        self._embedder = embedder
        self._index = index
        self._manifest = manifest

    def __call__(self) -> int:
        digest = self._source.digest()
        if self._manifest.digest() == digest:
            return 0

        chunks = self._source.load()
        if not chunks:
            raise ValueError("el documento no tiene secciones para indexar")

        vectors = self._embedder.embed([chunk.text for chunk in chunks], input_type="passage")
        self._index.replace(chunks, vectors)
        self._manifest.save(digest)
        return len(chunks)
