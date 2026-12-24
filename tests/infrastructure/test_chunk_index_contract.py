import os

import pytest

from mini_rag.domain.models import Chunk, ContentPart, MediaRef
from mini_rag.infrastructure.outbound.index.numpy_index import NumpyIndex


@pytest.fixture(params=["numpy", "qdrant", "postgres"])
def index(request, tmp_path):
    if request.param == "numpy":
        yield NumpyIndex(tmp_path / "index")
        return
    if request.param == "qdrant":
        pytest.importorskip("qdrant_client")
        from qdrant_client import QdrantClient

        from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndex

        qdrant = QdrantIndex(QdrantClient(":memory:"), collection="contract")
        yield qdrant
        qdrant.close()
        return
    url = os.getenv("MINI_RAG_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("MINI_RAG_TEST_POSTGRES_URL no está definida")
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("pgvector")
    pytest.importorskip("psycopg_pool")
    from pgvector.psycopg import register_vector
    from psycopg_pool import ConnectionPool

    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresIndex

    table = "mini_rag_contract"
    setup = psycopg.connect(url, autocommit=True)
    setup.execute("CREATE EXTENSION IF NOT EXISTS vector")
    setup.execute(f'DROP TABLE IF EXISTS "{table}"')
    setup.close()
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=2,
        kwargs={"autocommit": True},
        configure=register_vector,
    )
    pool.wait()
    index = PostgresIndex(pool, table=table)
    yield index
    index.close()
    cleanup = psycopg.connect(url, autocommit=True)
    cleanup.execute(f'DROP TABLE IF EXISTS "{table}"')
    cleanup.close()


def _chunk(section: str) -> Chunk:
    return Chunk.from_text(source="doc.md", section=section, text=f"texto de {section}")


def test_returns_best_match_first_and_honors_the_limit(index):
    index.replace([_chunk("A"), _chunk("B"), _chunk("C")], [[1, 0], [1, 1], [0, 1]])

    results = index.search([1.0, 0.0], limit=2)

    assert [result.chunk.section for result in results] == ["A", "B"]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score == pytest.approx(2**-0.5, abs=1e-4)


def test_empty_index_returns_nothing(index):
    assert index.search([1.0, 0.0], limit=3) == []


def test_ping_succeeds_after_replacing_content(index):
    index.replace([_chunk("A")], [[1.0, 0.0]])

    index.ping()


def test_limit_zero_returns_nothing(index):
    index.replace([_chunk("A")], [[1.0, 0.0]])

    assert index.search([1.0, 0.0], limit=0) == []


def test_zero_vector_returns_nothing(index):
    index.replace([_chunk("A")], [[1.0, 0.0]])

    assert index.search([0.0, 0.0], limit=1) == []


def test_rejects_more_chunks_than_vectors(index):
    with pytest.raises(ValueError):
        index.replace([_chunk("A"), _chunk("B")], [[1.0, 0.0]])


def test_rejects_vectors_with_different_dimensions(index):
    with pytest.raises(ValueError):
        index.replace([_chunk("A"), _chunk("B")], [[1.0, 0.0], [0.0, 1.0, 2.0]])


def test_rejects_query_with_mismatched_dimensions(index):
    index.replace([_chunk("A")], [[1.0, 0.0]])

    with pytest.raises(ValueError):
        index.search([1.0, 0.0, 0.0], limit=1)


def test_replaces_previous_content(index):
    index.replace([_chunk("A")], [[1.0, 0.0]])
    index.replace([_chunk("B")], [[0.0, 1.0]])

    assert [result.chunk.section for result in index.search([0.0, 1.0], limit=5)] == ["B"]


def test_round_trips_page_and_media_parts(index):
    media = MediaRef(kind="image", mime_type="image/png", digest="abc", name="foto.png")
    chunk = Chunk(
        source="doc.pdf",
        section="Página 1",
        parts=(ContentPart.from_text("Descripción."), ContentPart.from_media(media)),
        page=1,
    )
    index.replace([chunk], [[1.0, 0.0]])

    result = index.search([1.0, 0.0], limit=1)[0]

    assert result.chunk.page == 1
    assert result.chunk.parts == chunk.parts
    assert result.chunk.id == chunk.id
