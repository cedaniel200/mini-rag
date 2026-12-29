from pathlib import Path

import pytest

from mini_rag.infrastructure.outbound.document.config import ChunkerConfig, DocumentSourceConfig
from mini_rag.infrastructure.outbound.index.numpy_index import NumpyIndexConfig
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

    assert DocumentSourceConfig.from_env().paths == (Path("documento.md"),)


def test_document_accepts_comma_separated_paths(monkeypatch):
    monkeypatch.setenv("MINI_RAG_DOCUMENT", "documento.md, notas.md")

    assert DocumentSourceConfig.from_env().paths == (Path("documento.md"), Path("notas.md"))


def test_document_expands_a_folder_with_supported_files(monkeypatch, tmp_path: Path):
    (tmp_path / "b.txt").write_text("B", encoding="utf-8")
    (tmp_path / "a.md").write_text("A", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "ignorado.csv").write_text("C", encoding="utf-8")
    (tmp_path / "subcarpeta").mkdir()
    monkeypatch.setenv("MINI_RAG_DOCUMENT", str(tmp_path))

    paths = DocumentSourceConfig.from_env().paths

    assert [path.name for path in paths] == ["a.md", "b.txt", "c.pdf"]


def test_document_rejects_an_empty_value(monkeypatch):
    monkeypatch.setenv("MINI_RAG_DOCUMENT", " , ")

    with pytest.raises(ValueError):
        DocumentSourceConfig.from_env()


def test_document_rejects_duplicate_names(monkeypatch):
    monkeypatch.setenv("MINI_RAG_DOCUMENT", "uno/doc.md, dos/doc.md")

    with pytest.raises(ValueError, match="mismo nombre"):
        DocumentSourceConfig.from_env()


def test_chunker_defaults_to_size_with_overlap(monkeypatch):
    for name in ("MINI_RAG_CHUNKER", "MINI_RAG_CHUNK_MAX_CHARS", "MINI_RAG_CHUNK_OVERLAP"):
        monkeypatch.delenv(name, raising=False)

    config = ChunkerConfig.from_env()

    assert (config.strategy, config.max_chars, config.overlap) == ("size", 1800, 180)


def test_chunker_reads_its_values_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHUNKER", " BLOCKS ")
    monkeypatch.setenv("MINI_RAG_CHUNK_MAX_CHARS", "800")
    monkeypatch.setenv("MINI_RAG_CHUNK_OVERLAP", "80")

    config = ChunkerConfig.from_env()

    assert (config.strategy, config.max_chars, config.overlap) == ("blocks", 800, 80)


def test_chunker_rejects_a_non_integer_size(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHUNK_MAX_CHARS", "mucho")

    with pytest.raises(ValueError, match="entero"):
        ChunkerConfig.from_env()
