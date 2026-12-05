import pytest

from mini_rag.domain.models import Chunk
from mini_rag.infrastructure.index.numpy_index import NumpyIndex


def _chunk(section: str) -> Chunk:
    return Chunk(section=section, text=f"texto de {section}")


def test_returns_best_match_first():
    index = NumpyIndex()
    index.add([_chunk("A"), _chunk("B")], [[1.0, 0.0], [0.0, 1.0]])

    results = index.search([1.0, 0.0], limit=2)

    assert [result.chunk.section for result in results] == ["A", "B"]
    assert results[0].score == pytest.approx(1.0)


def test_respects_limit():
    index = NumpyIndex()
    index.add([_chunk("A"), _chunk("B"), _chunk("C")], [[1, 0], [1, 1], [0, 1]])

    assert len(index.search([1.0, 0.0], limit=2)) == 2


def test_empty_index_returns_nothing():
    assert NumpyIndex().search([1.0, 0.0], limit=3) == []


def test_zero_vector_returns_nothing():
    index = NumpyIndex()
    index.add([_chunk("A")], [[1.0, 0.0]])

    assert index.search([0.0, 0.0], limit=1) == []


def test_rejects_mismatched_dimensions():
    index = NumpyIndex()
    index.add([_chunk("A")], [[1.0, 0.0]])

    with pytest.raises(ValueError):
        index.search([1.0, 0.0, 0.0], limit=1)


def test_rejects_more_chunks_than_vectors():
    index = NumpyIndex()

    with pytest.raises(ValueError):
        index.add([_chunk("A"), _chunk("B")], [[1.0, 0.0]])


def test_can_add_in_two_batches():
    index = NumpyIndex()
    index.add([_chunk("A")], [[1.0, 0.0]])
    index.add([_chunk("B")], [[0.0, 1.0]])

    assert len(index.search([1.0, 0.0], limit=5)) == 2
