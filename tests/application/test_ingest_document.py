import pytest

from mini_rag.application.ingest_document import IngestDocument
from mini_rag.domain.models import (
    Chunk,
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
)


class FakeSource:
    def __init__(self, chunks, digest="hash-1", name="doc.md"):
        self._chunks = chunks
        self._digest = digest
        self._name = name

    def name(self):
        return self._name

    def load(self):
        return self._chunks

    def digest(self):
        return self._digest


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts, input_type="query"):
        self.calls.append((list(texts), input_type))
        return [[1.0, 2.0] for _ in texts]


class FakeIndex:
    def __init__(self):
        self.replaced = None

    def replace(self, chunks, vectors):
        self.replaced = (list(chunks), list(vectors))

    def search(self, vector, limit):
        return []


class FakeManifest:
    def __init__(self, record=None):
        self._record = record

    def load(self):
        return self._record

    def save(self, record):
        self._record = record


EMBEDDING = EmbeddingIdentity(provider="nvidia", model="nvidia/embed")


def _chunk() -> Chunk:
    return Chunk(source="doc.md", section="Uno", text="Texto uno.")


def _record(digest="hash-1", embedding=EMBEDDING, source="doc.md") -> IndexRecord:
    return IndexRecord(
        embedding=embedding,
        dimension=2,
        documents=(IndexedDocument(source=source, digest=digest),),
    )


def test_indexes_when_the_document_is_new():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 1
    assert index.replaced is not None
    assert embedder.calls == [(["Texto uno."], "passage")]
    assert manifest.load() == _record()


def test_skips_when_the_document_and_model_are_current():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record())
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 0
    assert index.replaced is None
    assert embedder.calls == []


def test_reindexes_when_the_embedding_model_changed():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record(embedding=EmbeddingIdentity("nvidia", "otro")))
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 1
    assert len(embedder.calls) == 1
    assert manifest.load() == _record()


def test_reindexes_when_the_source_name_changed():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record(source="otro.md"))
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, manifest, EMBEDDING)

    assert app() == 1
    assert index.replaced is not None


def test_rejects_a_document_without_sections():
    app = IngestDocument(FakeSource([]), FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError):
        app()
