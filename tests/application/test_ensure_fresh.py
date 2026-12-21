import pytest

from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import EmbeddingIdentity, IndexedDocument, IndexRecord


class FakeSource:
    def __init__(self, digest="hash-1", name="doc.md"):
        self._digest = digest
        self._name = name

    def name(self):
        return self._name

    def load(self):
        return []

    def digest(self):
        return self._digest


class FakeManifest:
    def __init__(self, record):
        self._record = record

    def load(self):
        return self._record

    def save(self, record):
        self._record = record


EMBEDDING = EmbeddingIdentity(provider="nvidia", model="nvidia/embed")


def _record(digest="hash-1", embedding=EMBEDDING, source="doc.md") -> IndexRecord:
    return IndexRecord(
        embedding=embedding,
        dimension=2,
        documents=(IndexedDocument(source=source, digest=digest),),
    )


def test_passes_when_the_index_matches_the_document_and_model():
    EnsureIndexFresh(FakeSource(), FakeManifest(_record()), EMBEDDING)()


def test_fails_when_the_document_changed():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(FakeSource("hash-2"), FakeManifest(_record()), EMBEDDING)()


def test_fails_when_the_embedding_model_changed():
    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(
            FakeSource(), FakeManifest(_record()), EmbeddingIdentity("nvidia", "otro")
        )()

    assert "modelo de embeddings" in str(error.value)


def test_fails_when_the_source_name_changed():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(FakeSource(name="otro.md"), FakeManifest(_record()), EMBEDDING)()


def test_fails_when_there_is_no_index_yet():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(FakeSource(), FakeManifest(None), EMBEDDING)()


def test_the_message_does_not_name_a_cli_command():
    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(FakeSource("hash-2"), FakeManifest(_record()), EMBEDDING)()

    assert "mini-rag" not in str(error.value)
