import pytest

from mini_rag.application.ingest_document import IngestDocument
from mini_rag.domain.models import (
    Block,
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
)
from mini_rag.infrastructure.outbound.document.chunkers import BlocksChunker, SizeLimitedChunker


class FakeSource:
    def __init__(self, blocks, digest="hash-1", name="doc.md"):
        self._blocks = blocks
        self._digest = digest
        self._name = name

    def name(self):
        return self._name

    def digest(self):
        return self._digest

    def extract(self):
        return self._blocks


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_documents(self, inputs):
        self.calls.append([item.text for item in inputs])
        return [[1.0, 2.0] for _ in inputs]

    def embed_query(self, input):
        return [1.0, 2.0]


class FakeIndex:
    def __init__(self):
        self.replaced = None

    def replace(self, chunks, vectors):
        self.replaced = (list(chunks), list(vectors))

    def search(self, vector, limit):
        return []

    def ping(self):
        return

    def close(self):
        return


class FakeManifest:
    def __init__(self, record=None):
        self._record = record

    def load(self):
        return self._record

    def save(self, record):
        self._record = record


EMBEDDING = EmbeddingIdentity(provider="nvidia", model="nvidia/embed")
INGESTION_PIPELINE = (IngestionStep(name="chunker", fingerprint="blocks"),)
CHUNKER = BlocksChunker()


def _block(text="Texto uno.", section="Uno", page=None) -> Block:
    return Block.from_text(section=section, text=text, page=page)


def _record(documents, embedding=EMBEDDING, ingestion_pipeline=INGESTION_PIPELINE) -> IndexRecord:
    return IndexRecord(
        embedding=embedding,
        dimension=2,
        documents=tuple(documents),
        ingestion_pipeline=ingestion_pipeline,
    )


def test_indexes_when_the_document_is_new():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    app = IngestDocument(
        [FakeSource([_block()])], CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE
    )

    count = app()

    assert count == 1
    assert index.replaced[0][0].source == "doc.md"
    assert embedder.calls == [["Texto uno."]]
    assert manifest.load() == _record([IndexedDocument(source="doc.md", digest="hash-1")])


def test_indexes_several_documents_together():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    sources = [
        FakeSource([_block(text="Texto uno.")], digest="hash-1", name="uno.md"),
        FakeSource([_block(text="Texto dos.")], digest="hash-2", name="dos.txt"),
    ]
    app = IngestDocument(sources, CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE)

    count = app()

    assert count == 2
    assert embedder.calls == [["Texto uno.", "Texto dos."]]
    assert manifest.load() == _record(
        [
            IndexedDocument(source="uno.md", digest="hash-1"),
            IndexedDocument(source="dos.txt", digest="hash-2"),
        ]
    )


def test_uses_the_configured_chunker():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    chunker = SizeLimitedChunker(max_chars=5, overlap=0)
    app = IngestDocument(
        [FakeSource([_block(text="abcdefghij")])],
        chunker,
        embedder,
        index,
        manifest,
        EMBEDDING,
        (IngestionStep(name="chunker", fingerprint=chunker.fingerprint()),),
    )

    count = app()

    assert count == 2
    assert embedder.calls == [["abcde", "fghij"]]


def test_skips_when_the_documents_chunker_and_model_are_current():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="doc.md", digest="hash-1")]))
    app = IngestDocument(
        [FakeSource([_block()])], CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE
    )

    count = app()

    assert count == 0
    assert index.replaced is None
    assert embedder.calls == []


def test_reindexes_when_the_document_changes():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="doc.md", digest="hash-1")]))
    app = IngestDocument(
        [FakeSource([_block()], digest="hash-2")],
        CHUNKER,
        embedder,
        index,
        manifest,
        EMBEDDING,
        INGESTION_PIPELINE,
    )

    assert app() == 1
    assert manifest.load() == _record([IndexedDocument(source="doc.md", digest="hash-2")])


def test_reindexes_when_a_document_is_added():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest(_record([IndexedDocument(source="uno.md", digest="hash-1")]))
    sources = [
        FakeSource([_block(text="Texto uno.")], digest="hash-1", name="uno.md"),
        FakeSource([_block(text="Texto dos.")], digest="hash-2", name="dos.md"),
    ]
    app = IngestDocument(sources, CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE)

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
    app = IngestDocument(
        [FakeSource([_block()])], CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE
    )

    assert app() == 1
    assert manifest.load().embedding == EMBEDDING


def test_reindexes_when_the_ingestion_pipeline_changed():
    index = FakeIndex()
    embedder = FakeEmbedder()
    other = (IngestionStep(name="chunker", fingerprint="size:10:0"),)
    manifest = FakeManifest(
        _record([IndexedDocument(source="doc.md", digest="hash-1")], ingestion_pipeline=other)
    )
    app = IngestDocument(
        [FakeSource([_block()])], CHUNKER, embedder, index, manifest, EMBEDDING, INGESTION_PIPELINE
    )

    assert app() == 1
    assert manifest.load().ingestion_pipeline == INGESTION_PIPELINE


def test_rejects_two_documents_with_the_same_name():
    sources = [
        FakeSource([_block()], digest="hash-1", name="doc.md"),
        FakeSource([_block(text="Otro.")], digest="hash-2", name="doc.md"),
    ]
    app = IngestDocument(sources, CHUNKER, FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError, match="mismo nombre"):
        app()


def test_rejects_a_document_without_sections():
    app = IngestDocument(
        [FakeSource([])], CHUNKER, FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING
    )

    with pytest.raises(ValueError):
        app()


def test_rejects_when_one_of_the_documents_has_no_sections():
    sources = [
        FakeSource([_block()], digest="hash-1", name="uno.md"),
        FakeSource([], digest="hash-2", name="vacio.pdf"),
    ]
    app = IngestDocument(sources, CHUNKER, FakeEmbedder(), FakeIndex(), FakeManifest(), EMBEDDING)

    with pytest.raises(ValueError, match="vacio.pdf"):
        app()
