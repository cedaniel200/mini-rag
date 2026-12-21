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


def _chunk(source="doc.md", section="Uno", text="Texto uno.") -> Chunk:
    return Chunk.from_text(source=source, section=section, text=text)


def _record(documents, embedding=EMBEDDING) -> IndexRecord:
    return IndexRecord(embedding=embedding, dimension=2, documents=tuple(documents))


def test_indexes_when_the_document_is_new():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    app = IngestDocument([FakeSource([_chunk()])], embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 1
    assert index.replaced is not None
    assert embedder.calls == [(["Texto uno."], "passage")]
    assert manifest.load() == _record([IndexedDocument(source="doc.md", digest="hash-1")])


def test_indexes_several_documents_together():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    sources = [
        FakeSource([_chunk(text="Texto uno.")], digest="hash-1", name="uno.md"),
        FakeSource([_chunk(text="Texto dos.")], digest="hash-2", name="dos.txt"),
    ]
    app = IngestDocument(sources, embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 2
    assert embedder.calls == [(["Texto uno.", "Texto dos."], "passage")]
    assert manifest.load() == _record(
        [
            IndexedDocument(source="uno.md", digest="hash-1"),
            IndexedDocument(source="dos.txt", digest="hash-2"),
        ]
    )


def test_skips_when_the_documents_and_model_are_current():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="doc.md", digest="hash-1")]))
    app = IngestDocument([FakeSource([_chunk()])], embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 0
    assert index.replaced is None
    assert embedder.calls == []


def test_reindexes_when_a_document_changes():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="doc.md", digest="hash-1")]))
    app = IngestDocument(
        [FakeSource([_chunk()], digest="hash-2")], embedder, index, manifest, EMBEDDING
    )

    assert app() == 1
    assert manifest.load() == _record([IndexedDocument(source="doc.md", digest="hash-2")])


def test_reindexes_when_a_document_is_added():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="uno.md", digest="hash-1")]))
    sources = [
        FakeSource([_chunk(source="uno.md", text="Texto uno.")], digest="hash-1", name="uno.md"),
        FakeSource([_chunk(source="dos.md", text="Texto dos.")], digest="hash-2", name="dos.md"),
    ]
    app = IngestDocument(sources, embedder, index, manifest, EMBEDDING)

    assert app() == 2
    assert len(manifest.load().documents) == 2


def test_reindexes_when_the_embedding_model_changed():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(
        _record(
            [IndexedDocument(source="doc.md", digest="hash-1")],
            embedding=EmbeddingIdentity("nvidia", "otro"),
        )
    )
    app = IngestDocument([FakeSource([_chunk()])], embedder, index, manifest, EMBEDDING)

    count = app()

    assert count == 1
    assert len(embedder.calls) == 1
    assert manifest.load().embedding == EMBEDDING


def test_rejects_two_documents_with_the_same_name():
    sources = [
        FakeSource([_chunk()], digest="hash-1", name="doc.md"),
        FakeSource([_chunk(text="Otro.")], digest="hash-2", name="doc.md"),
    ]
    app = IngestDocument(sources, FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError, match="mismo nombre"):
        app()


def test_rejects_a_document_without_sections():
    app = IngestDocument([FakeSource([])], FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError):
        app()


def test_rejects_when_one_of_the_documents_has_no_sections():
    sources = [
        FakeSource([_chunk()], digest="hash-1", name="uno.md"),
        FakeSource([], digest="hash-2", name="vacio.pdf"),
    ]
    app = IngestDocument(sources, FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError, match="vacio.pdf"):
        app()
