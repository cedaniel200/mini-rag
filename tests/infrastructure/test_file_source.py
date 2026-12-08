from pathlib import Path

from mini_rag.infrastructure.document.file_source import MarkdownFileSource


def test_loads_the_chunks_of_a_file(tmp_path: Path):
    document = tmp_path / "documento.md"
    document.write_text("## Uno\nTexto uno.\n\n## Dos\nTexto dos.\n", encoding="utf-8")

    chunks = MarkdownFileSource(document).load()

    assert [chunk.section for chunk in chunks] == ["Uno", "Dos"]
