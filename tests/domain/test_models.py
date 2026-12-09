import pytest

from mini_rag.domain.models import Answer, Chunk, Citation, RetrievedChunk


def test_chunk_derives_a_stable_id():
    first = Chunk(source="doc.md", section="Uno", text="Texto.")
    second = Chunk(source="doc.md", section="Uno", text="Texto.")

    assert first.id == second.id
    assert len(first.id) == 16


def test_chunk_id_changes_with_the_text():
    first = Chunk(source="doc.md", section="Uno", text="Texto.")
    second = Chunk(source="doc.md", section="Uno", text="Texto!")

    assert first.id != second.id


def test_chunk_id_changes_with_the_source():
    first = Chunk(source="uno.md", section="Uno", text="Texto.")
    second = Chunk(source="dos.md", section="Uno", text="Texto.")

    assert first.id != second.id


def test_chunk_rejects_an_empty_source():
    with pytest.raises(ValueError):
        Chunk(source="  ", section="Uno", text="Texto.")


def test_chunk_rejects_an_empty_section():
    with pytest.raises(ValueError):
        Chunk(source="doc.md", section="  ", text="Texto.")


def test_chunk_rejects_an_empty_text():
    with pytest.raises(ValueError):
        Chunk(source="doc.md", section="Uno", text="   ")


def test_answer_keeps_its_citations():
    citation = Citation(chunk_id="a1b2c3", section="Composición", text="18 %", score=0.83)

    answer = Answer(text="18 %", citations=(citation,))

    assert answer.citations == (citation,)
    assert answer.citations[0].score == 0.83


def test_answer_starts_without_citations():
    assert Answer(text="No aparece en el documento.").citations == ()


def test_answer_rejects_empty_text():
    with pytest.raises(ValueError):
        Answer(text=" ")


def test_citation_copies_a_retrieved_chunk():
    chunk = Chunk(source="doc.md", section="Uno", text="Texto.")

    citation = Citation.from_retrieved(RetrievedChunk(chunk=chunk, score=0.5))

    assert citation.chunk_id == chunk.id
    assert (citation.section, citation.text, citation.score) == ("Uno", "Texto.", 0.5)
