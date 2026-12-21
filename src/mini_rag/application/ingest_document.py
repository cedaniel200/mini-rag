"""Caso de uso: indexar los documentos.

Es idempotente: si los documentos, el chunker y el modelo de embeddings no
cambiaron desde la última ingesta, no vuelve a llamar al modelo.
"""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import (
    Chunk,
    EmbeddingIdentity,
    EmbeddingInput,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
)
from mini_rag.domain.ports import (
    Chunker,
    ChunkIndex,
    DocumentExtractor,
    Embedder,
    IndexManifest,
)


class IngestDocument:
    """Lee los documentos, los trocea, los vectoriza y reemplaza el índice."""

    def __init__(
        self,
        sources: Sequence[DocumentExtractor],
        chunker: Chunker,
        embedder: Embedder,
        index: ChunkIndex,
        manifest: IndexManifest,
        embedding: EmbeddingIdentity,
        ingestion_pipeline: Sequence[IngestionStep] = (),
    ) -> None:
        if not sources:
            raise ValueError("se necesita al menos un documento")
        self._sources = tuple(sources)
        self._chunker = chunker
        self._embedder = embedder
        self._index = index
        self._manifest = manifest
        self._embedding = embedding
        self._ingestion_pipeline = tuple(ingestion_pipeline)

    def __call__(self) -> int:
        documents = self._documents()
        current = self._manifest.load()
        if (
            current is not None
            and current.embedding == self._embedding
            and current.ingestion_pipeline == self._ingestion_pipeline
        ):
            if set(current.documents) == set(documents):
                return 0

        chunks: list[Chunk] = []
        for source in self._sources:
            blocks = source.extract()
            if not blocks:
                raise ValueError(f"el documento {source.name()} no tiene secciones para indexar")
            chunks.extend(self._chunker.chunk(source.name(), blocks))
        if not chunks:
            raise ValueError("los documentos no tienen fragmentos para indexar")

        inputs = [EmbeddingInput.from_chunk(chunk) for chunk in chunks]
        vectors = self._embedder.embed_documents(inputs)
        self._index.replace(chunks, vectors)
        self._manifest.save(
            IndexRecord(
                embedding=self._embedding,
                dimension=len(vectors[0]),
                documents=tuple(documents),
                ingestion_pipeline=self._ingestion_pipeline,
            )
        )
        return len(chunks)

    def _documents(self) -> list[IndexedDocument]:
        documents: list[IndexedDocument] = []
        seen: set[str] = set()
        for source in self._sources:
            name = source.name()
            if name in seen:
                raise ValueError(f"hay dos documentos con el mismo nombre: {name}")
            seen.add(name)
            documents.append(IndexedDocument(source=name, digest=source.digest()))
        return documents
