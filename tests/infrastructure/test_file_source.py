from pathlib import Path

import pytest

from mini_rag.infrastructure.document.file_source import (
    MarkdownFileSource,
    PdfFileSource,
    TextFileSource,
    file_source_for,
)


def _build_pdf(*texts: str) -> bytes:
    first_page = 3
    page_ids = [first_page + 2 * index for index in range(len(texts))]
    font_id = first_page + 2 * len(texts)
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(texts)} >>".encode(),
    ]
    for index, text in enumerate(texts):
        content_id = page_ids[index] + 1
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(page.encode())
        objects.append(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content.encode()
            + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    output = b"%PDF-1.4\n"
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode()
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode()
    return output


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


def test_text_source_splits_paragraphs(tmp_path: Path):
    document = tmp_path / "notas.txt"
    document.write_text("Primero.\n\nSegundo.\n", encoding="utf-8")

    chunks = TextFileSource(document).load()

    assert [(chunk.section, chunk.text) for chunk in chunks] == [
        ("Párrafo 1", "Primero."),
        ("Párrafo 2", "Segundo."),
    ]


def test_pdf_source_extracts_one_chunk_per_page_with_text(tmp_path: Path):
    document = tmp_path / "informe.pdf"
    document.write_bytes(_build_pdf("Hola", "", "Mundo"))

    chunks = PdfFileSource(document).load()

    assert [chunk.section for chunk in chunks] == ["Página 1", "Página 3"]
    assert [chunk.page for chunk in chunks] == [1, 3]
    assert "Hola" in chunks[0].text
    assert "Mundo" in chunks[1].text
    assert all(chunk.source == "informe.pdf" for chunk in chunks)


def test_pdf_source_rejects_a_file_that_is_not_a_pdf(tmp_path: Path):
    document = tmp_path / "roto.pdf"
    document.write_bytes(b"esto no es un pdf")

    with pytest.raises(ValueError, match="no se pudo leer"):
        PdfFileSource(document).load()


def test_pdf_source_rejects_an_encrypted_pdf(tmp_path: Path, monkeypatch):
    document = tmp_path / "cifrado.pdf"
    document.write_bytes(b"%PDF-1.4\n")

    class FakeReader:
        is_encrypted = True

    monkeypatch.setattr(
        "mini_rag.infrastructure.document.file_source.PdfReader", lambda path: FakeReader()
    )

    with pytest.raises(ValueError, match="contraseña"):
        PdfFileSource(document).load()


def test_picks_the_source_by_suffix(tmp_path: Path):
    markdown = tmp_path / "a.md"
    text = tmp_path / "b.txt"
    pdf = tmp_path / "c.pdf"
    for path in (markdown, text, pdf):
        path.write_text("x", encoding="utf-8")

    assert isinstance(file_source_for(markdown), MarkdownFileSource)
    assert isinstance(file_source_for(text), TextFileSource)
    assert isinstance(file_source_for(pdf), PdfFileSource)


def test_rejects_an_unsupported_format():
    with pytest.raises(ValueError, match="formato no soportado"):
        file_source_for(Path("datos.csv"))
