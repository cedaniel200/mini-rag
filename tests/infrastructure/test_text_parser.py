from mini_rag.infrastructure.document.text_parser import split_plain_text

SOURCE = "notas.txt"


def test_splits_one_chunk_per_paragraph():
    text = "Primer párrafo.\n\nSegundo párrafo.\n  \nTercero.\n"

    chunks = split_plain_text(text, source=SOURCE)

    assert [(chunk.section, chunk.text) for chunk in chunks] == [
        ("Párrafo 1", "Primer párrafo."),
        ("Párrafo 2", "Segundo párrafo."),
        ("Párrafo 3", "Tercero."),
    ]
    assert all(chunk.source == SOURCE for chunk in chunks)


def test_a_single_paragraph_becomes_one_document_chunk():
    chunks = split_plain_text("Solo texto.", source=SOURCE)

    assert len(chunks) == 1
    assert chunks[0].section == "Documento"


def test_blank_text_returns_no_chunks():
    assert split_plain_text("   \n\n  ", source=SOURCE) == []
