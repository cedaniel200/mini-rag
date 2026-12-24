from mini_rag.infrastructure.outbound.document.text_parser import extract_text_blocks


def test_splits_one_block_per_paragraph():
    text = "Primer párrafo.\n\nSegundo párrafo.\n  \nTercero.\n"

    blocks = extract_text_blocks(text)

    assert [(block.section, block.text) for block in blocks] == [
        ("Párrafo 1", "Primer párrafo."),
        ("Párrafo 2", "Segundo párrafo."),
        ("Párrafo 3", "Tercero."),
    ]


def test_a_single_paragraph_becomes_one_document_block():
    blocks = extract_text_blocks("Solo texto.")

    assert len(blocks) == 1
    assert blocks[0].section == "Documento"


def test_blank_text_returns_no_blocks():
    assert extract_text_blocks("   \n\n  ") == []
