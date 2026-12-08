import pytest

from mini_rag.domain.models import Answer, Chunk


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


def test_answer_keeps_sources():
    answer = Answer(text="18 %", sources=("Composición",))

    assert answer.sources == ("Composición",)


def test_answer_rejects_empty_text():
    with pytest.raises(ValueError):
        Answer(text=" ", sources=())
