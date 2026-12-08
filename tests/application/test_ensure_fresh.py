import pytest

from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.domain.errors import StaleIndexError


class FakeSource:
    def __init__(self, digest):
        self._digest = digest

    def load(self):
        return []

    def digest(self):
        return self._digest


class FakeManifest:
    def __init__(self, digest):
        self._digest = digest

    def digest(self):
        return self._digest

    def save(self, digest):
        self._digest = digest


def test_passes_when_the_index_matches_the_document():
    EnsureIndexFresh(FakeSource("hash-1"), FakeManifest("hash-1"))()


def test_fails_when_the_document_changed():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(FakeSource("hash-2"), FakeManifest("hash-1"))()


def test_fails_when_there_is_no_index_yet():
    with pytest.raises(StaleIndexError):
        EnsureIndexFresh(FakeSource("hash-1"), FakeManifest(None))()


def test_the_message_does_not_name_a_cli_command():
    with pytest.raises(StaleIndexError) as error:
        EnsureIndexFresh(FakeSource("hash-2"), FakeManifest("hash-1"))()

    assert "mini-rag" not in str(error.value)
