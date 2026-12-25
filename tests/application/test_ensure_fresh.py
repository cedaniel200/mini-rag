from typing import cast

import pytest

from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import (
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
    SimilarityMetric,
)


class FakeSource:
    def __init__(self, digest="hash-1", name="doc.md"):
        self._digest = digest
        self._name = name

    def name(self):
        return self._name

    def digest(self):
        return self._digest

    def extract(self):
        return []


class FakeManifest:
    def __init__(self, record):
        self._record = record

    def load(self):
        return self._record

    def save(self, record):
        self._record = record


EMBEDDING = EmbeddingIdentity(provider="nvidia", model="nvidia/embed")
INGESTION_PIPELINE = (IngestionStep(name="chunker", fingerprint="size:1800:180"),)


def _record(
    documents=None, embedding=EMBEDDING, ingestion_pipeline=INGESTION_PIPELINE
) -> IndexRecord:
    if documents is None:
        documents = [IndexedDocument(source="doc.md", digest="hash-1")]
    return IndexRecord(
        embedding=embedding,
        dimension=2,
        documents=tuple(documents),
        ingestion_pipeline=ingestion_pipeline,
    )


def test_passes_when_the_index_matches_documents_model_and_ingestion_pipeline():
    EnsureIndexFresh([FakeSource()], FakeManifest(_record()), EMBEDDING, INGESTION_PIPELINE)()


def test_passes_with_several_documents():
    documents = [
        IndexedDocument(source="uno.md", digest="hash-1"),
        IndexedDocument(source="dos.md", digest="hash-2"),
    ]
    sources = [FakeSource("hash-1", "uno.md"), FakeSource("hash-2", "dos.md")]

    EnsureIndexFresh(sources, FakeManifest(_record(documents)), EMBEDDING, INGESTION_PIPELINE)()


def test_fails_when_a_document_changed():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(
            [FakeSource("hash-2")], FakeManifest(_record()), EMBEDDING, INGESTION_PIPELINE
        )()


def test_fails_when_a_document_is_added():
    sources = [FakeSource(), FakeSource("hash-2", "dos.md")]

    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(sources, FakeManifest(_record()), EMBEDDING, INGESTION_PIPELINE)()


def test_fails_when_the_source_name_changed():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(
            [FakeSource(name="otro.md")], FakeManifest(_record()), EMBEDDING, INGESTION_PIPELINE
        )()


def test_fails_when_the_embedding_model_changed():
    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            [FakeSource()],
            FakeManifest(_record()),
            EmbeddingIdentity("nvidia", "otro"),
            INGESTION_PIPELINE,
        )()

    assert "modelo de embeddings" in str(error.value)


def test_fails_when_the_embedding_modalities_changed():
    other = EmbeddingIdentity("nvidia", "nvidia/embed", modalities=("text", "image"))

    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            [FakeSource()], FakeManifest(_record(embedding=other)), EMBEDDING, INGESTION_PIPELINE
        )()

    assert "modelo de embeddings" in str(error.value)


def test_fails_when_the_embedding_metric_changed():
    # Hoy solo existe COSINE; se simula una métrica futura para probar la frescura.
    other = EmbeddingIdentity("nvidia", "nvidia/embed", metric=cast(SimilarityMetric, "dot"))

    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            [FakeSource()], FakeManifest(_record(embedding=other)), EMBEDDING, INGESTION_PIPELINE
        )()

    assert "modelo de embeddings" in str(error.value)


def test_fails_when_the_ingestion_pipeline_changed():
    other = (IngestionStep(name="chunker", fingerprint="blocks"),)

    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            [FakeSource()],
            FakeManifest(_record(ingestion_pipeline=other)),
            EMBEDDING,
            INGESTION_PIPELINE,
        )()

    assert "ingesta" in str(error.value)


def test_fails_when_there_is_no_index_yet():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh([FakeSource()], FakeManifest(None), EMBEDDING, INGESTION_PIPELINE)()


def test_the_message_does_not_name_a_cli_command():
    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            [FakeSource("hash-2")], FakeManifest(_record()), EMBEDDING, INGESTION_PIPELINE
        )()

    assert "mini-rag" not in str(error.value)
