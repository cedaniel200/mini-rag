from pathlib import Path

import pytest

from mini_rag.infrastructure.document.file_source import MarkdownFileSource, file_source_for


def test_loads_the_chunks_of_a_file(tmp_path: Path):
    document = tmp_path / "documento.md"
    document.write_text("## Uno\nTexto uno.\n\n## Dos\nTexto dos.\n", encoding="utf-8")

    chunks = MarkdownFileSource(document).load()

    assert [chunk.section for chunk in chunks] == ["Uno", "Dos"]
    assert all(chunk.source == "documento.md" for chunk in chunks)


def test_name_is_the_file_name(tmp_path: Path):
    document = tmp_path / "documento.md"
    document.write_text("## Uno\nTexto uno.\n", encoding="utf-8")

    assert MarkdownFileSource(document).name() == "documento.md"


def test_digest_is_stable_and_changes_with_the_content(tmp_path: Path):
    document = tmp_path / "documento.md"
    document.write_text("## Uno\nTexto uno.\n", encoding="utf-8")
    source = MarkdownFileSource(document)

    first = source.digest()
    document.write_text("## Uno\nTexto uno.\n\n## Dos\nTexto dos.\n", encoding="utf-8")

    assert source.digest() != first


def test_picks_the_markdown_source_by_suffix(tmp_path: Path):
    for name in ("a.md", "b.markdown"):
        path = tmp_path / name
        path.write_text("## Uno\nTexto.\n", encoding="utf-8")
        assert isinstance(file_source_for(path), MarkdownFileSource)


def test_rejects_an_unsupported_format():
    with pytest.raises(ValueError, match="formato no soportado"):
        file_source_for(Path("datos.csv"))
