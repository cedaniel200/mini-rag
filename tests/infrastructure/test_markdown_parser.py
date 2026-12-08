from mini_rag.infrastructure.document.markdown_parser import split_markdown

SOURCE = "documento.md"


def test_splits_one_chunk_per_section():
    text = "# La miel\n\n## Qué es\nEs dulce.\n\n## Composición\nTiene azúcar.\n"

    chunks = split_markdown(text, source=SOURCE)

    assert [(chunk.section, chunk.text) for chunk in chunks] == [
        ("Qué es", "Es dulce."),
        ("Composición", "Tiene azúcar."),
    ]
    assert all(chunk.source == SOURCE for chunk in chunks)


def test_ignores_text_before_the_first_section():
    text = "Introducción sin título.\n\n## Uno\nTexto.\n"

    assert [chunk.section for chunk in split_markdown(text, source=SOURCE)] == ["Uno"]


def test_skips_sections_without_body():
    text = "## Vacía\n\n## Con texto\nAlgo.\n"

    assert [chunk.section for chunk in split_markdown(text, source=SOURCE)] == ["Con texto"]


def test_document_without_sections_becomes_one_chunk():
    chunks = split_markdown("Solo texto.", source=SOURCE)

    assert len(chunks) == 1
    assert chunks[0].section == "Documento"


def test_blank_document_returns_no_chunks():
    assert split_markdown("   \n", source=SOURCE) == []
