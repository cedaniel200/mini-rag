from mini_rag.infrastructure.outbound.document.markdown_parser import extract_markdown_blocks


def test_splits_one_block_per_section():
    text = "# La miel\n\n## Qué es\nEs dulce.\n\n## Composición\nTiene azúcar.\n"

    blocks = extract_markdown_blocks(text)

    assert [(block.section, block.text) for block in blocks] == [
        ("Qué es", "Es dulce."),
        ("Composición", "Tiene azúcar."),
    ]


def test_ignores_text_before_the_first_section():
    text = "Introducción sin título.\n\n## Uno\nTexto.\n"

    assert [block.section for block in extract_markdown_blocks(text)] == ["Uno"]


def test_skips_sections_without_body():
    text = "## Vacía\n\n## Con texto\nAlgo.\n"

    assert [block.section for block in extract_markdown_blocks(text)] == ["Con texto"]


def test_document_without_sections_becomes_one_block():
    blocks = extract_markdown_blocks("Solo texto.")

    assert len(blocks) == 1
    assert blocks[0].section == "Documento"


def test_blank_document_returns_no_blocks():
    assert extract_markdown_blocks("   \n") == []
