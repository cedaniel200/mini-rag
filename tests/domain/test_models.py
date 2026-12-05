import pytest

from mini_rag.domain.models import Answer, Chunk


def test_chunk_keeps_section_and_text():
    chunk = Chunk(section="Composicion", text="La miel tiene 18 % de agua.")

    assert chunk.section == "Composicion"
    assert chunk.text == "La miel tiene 18 % de agua."


def test_chunk_rejects_empty_section():
    with pytest.raises(ValueError):
        Chunk(section="  ", text="texto")


def test_chunk_rejects_empty_text():
    with pytest.raises(ValueError):
        Chunk(section="Composicion", text="   ")


def test_answer_keeps_sources():
    answer = Answer(text="18 %", sources=("Composicion",))

    assert answer.sources == ("Composicion",)


def test_answer_rejects_empty_text():
    with pytest.raises(ValueError):
        Answer(text=" ", sources=())
