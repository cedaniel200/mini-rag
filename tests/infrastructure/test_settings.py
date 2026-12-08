from pathlib import Path

from mini_rag.infrastructure.document.config import MarkdownSourceConfig
from mini_rag.infrastructure.index.config import NumpyIndexConfig
from mini_rag.infrastructure.settings import Settings


def test_reads_top_k_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINI_RAG_TOP_K", "5")

    assert Settings.from_env().top_k == 5


def test_defaults_to_three(monkeypatch):
    monkeypatch.delenv("MINI_RAG_TOP_K", raising=False)

    assert Settings.from_env().top_k == 3


def test_index_dir_defaults_to_index(monkeypatch):
    monkeypatch.delenv("MINI_RAG_INDEX_DIR", raising=False)

    assert NumpyIndexConfig.from_env().path == Path("index")


def test_document_defaults_to_documento(monkeypatch):
    monkeypatch.delenv("MINI_RAG_DOCUMENT", raising=False)

    assert MarkdownSourceConfig.from_env().path == Path("documento.md")
