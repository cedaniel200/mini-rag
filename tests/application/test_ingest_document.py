import pytest

from mini_rag.application.ingest_document import IngestDocument
from mini_rag.domain.models import Chunk


class FakeSource:
    def __init__(self, chunks, digest="hash-1"):
        self._chunks = chunks
        self._digest = digest

    def load(self):
        return self._chunks

    def digest(self):
        return self._digest


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts, input_type="query"):
        self.calls.append((list(texts), input_type))
        return [[1.0] for _ in texts]


class FakeIndex:
    def __init__(self):
        self.replaced = None

    def replace(self, chunks, vectors):
        self.replaced = (list(chunks), list(vectors))

    def search(self, vector, limit):
        return []


class FakeManifest:
    def __init__(self, digest=None):
        self._digest = digest

    def digest(self):
        return self._digest

    def save(self, digest):
        self._digest = digest


def _chunk() -> Chunk:
    return Chunk(source="doc.md", section="Uno", text="Texto uno.")


def test_indexes_when_the_document_is_new():
    index = FakeIndex()
    embedder = FakeEmbedder()
    manifest = FakeManifest()
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, manifest)

    count = app()

    assert count == 1
    assert index.replaced is not None
    assert embedder.calls == [(["Texto uno."], "passage")]
    assert manifest.digest() == "hash-1"


def test_skips_when_the_document_is_already_indexed():
    index = FakeIndex()
    embedder = FakeEmbedder()
    app = IngestDocument(FakeSource([_chunk()]), embedder, index, FakeManifest("hash-1"))

    count = app()

    assert count == 0
    assert index.replaced is None
    assert embedder.calls == []


def test_rejects_a_document_without_sections():
    app = IngestDocument(FakeSource([]), FakeEmbedder(), FakeIndex(), FakeManifest())

    with pytest.raises(ValueError):
        app()
