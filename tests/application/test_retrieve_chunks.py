import pytest

from mini_rag.application.retrieve_chunks import RetrieveChunks
from mini_rag.domain.models import Chunk
from mini_rag.infrastructure.outbound.index.numpy_index import NumpyIndex


class FakeEmbedder:
    def embed_documents(self, inputs):
        return [[1.0, 0.0] for _ in inputs]

    def embed_query(self, input):
        return [1.0, 0.0]


def _index() -> NumpyIndex:
    index = NumpyIndex()
    index.replace(
        [
            Chunk.from_text(source="doc.md", section="Composición", text="18 % de agua."),
            Chunk.from_text(source="doc.md", section="Datos", text="320 variedades."),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    return index


def test_returns_the_closest_chunks_with_their_score():
    retrieve = RetrieveChunks(index=_index(), embedder=FakeEmbedder(), top_k=2)

    citations = retrieve("¿Cuánta agua tiene la miel?")

    assert [citation.section for citation in citations] == ["Composición", "Datos"]
    assert citations[0].score > citations[1].score


def test_respects_top_k():
    retrieve = RetrieveChunks(index=_index(), embedder=FakeEmbedder(), top_k=1)

    assert len(retrieve("pregunta")) == 1


def test_with_an_empty_index_returns_nothing():
    retrieve = RetrieveChunks(index=NumpyIndex(), embedder=FakeEmbedder())

    assert retrieve("pregunta") == ()


def test_rejects_an_empty_question():
    retrieve = RetrieveChunks(index=_index(), embedder=FakeEmbedder())

    with pytest.raises(ValueError):
        retrieve("   ")


def test_rejects_top_k_below_one():
    with pytest.raises(ValueError):
        RetrieveChunks(index=_index(), embedder=FakeEmbedder(), top_k=0)
