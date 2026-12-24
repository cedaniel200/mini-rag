import os

import pytest

from mini_rag.domain.models import Chunk

URL = os.getenv("MINI_RAG_TEST_POSTGRES_URL")
if not URL:
    pytest.skip("MINI_RAG_TEST_POSTGRES_URL no está definida", allow_module_level=True)

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("psycopg_pool")

import psycopg  # noqa: E402
from pgvector.psycopg import register_vector  # noqa: E402
from psycopg_pool import ConnectionPool  # noqa: E402

from mini_rag.infrastructure.outbound.index.config import VectorStoreConfig  # noqa: E402
from mini_rag.infrastructure.outbound.index.factory import build_vector_store  # noqa: E402
from mini_rag.infrastructure.outbound.index.postgres_index import PostgresIndex  # noqa: E402


def _connect():
    connection = psycopg.connect(URL, autocommit=True)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    return connection


def _drop(table: str) -> None:
    connection = _connect()
    try:
        connection.execute(f'DROP TABLE IF EXISTS "{table}"')
        connection.execute(f'DROP TABLE IF EXISTS "{table}__new"')
    finally:
        connection.close()


def _table_exists(connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = current_schema() AND table_name = %s",
        (table,),
    ).fetchone()
    return row is not None


def _index_definitions(connection, table: str) -> list[str]:
    rows = connection.execute(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND tablename = %s",
        (table,),
    ).fetchall()
    return [row[0] for row in rows]


def _pool():
    setup = _connect()
    setup.close()
    pool = ConnectionPool(
        URL,
        min_size=1,
        max_size=3,
        kwargs={"autocommit": True},
        configure=register_vector,
    )
    pool.wait()
    return pool


def test_persists_across_connections():
    table = "mini_rag_persist"
    chunk = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")
    first = PostgresIndex(_pool(), table=table)
    first.replace([chunk], [[1.0, 0.0]])
    first.close()

    second = PostgresIndex(_pool(), table=table)
    results = second.search([1.0, 0.0], limit=1)
    second.ping()
    second.close()
    cleanup = _connect()
    cleanup.execute(f'DROP TABLE IF EXISTS "{table}"')
    cleanup.close()

    assert [result.chunk.id for result in results] == [chunk.id]


def test_replace_builds_hnsw_index_and_swaps_without_staging():
    table = "mini_rag_swap"
    _drop(table)
    index = PostgresIndex(_pool(), table=table)
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto uno.")
    second = Chunk.from_text(source="doc.md", section="Dos", text="Texto dos.")
    try:
        index.replace([first], [[1.0, 0.0]])
        connection = _connect()
        try:
            definitions = _index_definitions(connection, table)
            assert not _table_exists(connection, f"{table}__new")
        finally:
            connection.close()
        hnsw = [definition for definition in definitions if "using hnsw" in definition.lower()]
        assert len(hnsw) == 1
        assert "vector_cosine_ops" in hnsw[0]

        index.replace([second], [[0.0, 1.0]])
        results = index.search([0.0, 1.0], limit=5)
        connection = _connect()
        try:
            definitions = _index_definitions(connection, table)
            assert not _table_exists(connection, f"{table}__new")
        finally:
            connection.close()
        hnsw = [definition for definition in definitions if "using hnsw" in definition.lower()]
        assert len(hnsw) == 1
        assert [result.chunk.id for result in results] == [second.id]

        index.replace([], [])
        connection = _connect()
        try:
            assert not _table_exists(connection, table)
            assert not _table_exists(connection, f"{table}__new")
        finally:
            connection.close()
        assert index.search([0.0, 1.0], limit=5) == []
    finally:
        index.close()
        _drop(table)


def test_replace_and_search_with_halfvec_dimension():
    table = "mini_rag_halfvec"
    _drop(table)
    index = PostgresIndex(_pool(), table=table)
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto uno.")
    second = Chunk.from_text(source="doc.md", section="Dos", text="Texto dos.")
    query = [1.0] + [0.0] * 2000
    other = [0.0, 1.0] + [0.0] * 1999
    try:
        index.replace([first, second], [query, other])

        results = index.search(query, limit=2)
        connection = _connect()
        try:
            definitions = _index_definitions(connection, table)
            assert not _table_exists(connection, f"{table}__new")
        finally:
            connection.close()
        hnsw = [definition for definition in definitions if "using hnsw" in definition.lower()]

        assert len(hnsw) == 1
        assert "halfvec" in hnsw[0]
        assert "halfvec_cosine_ops" in hnsw[0]
        assert [result.chunk.id for result in results] == [first.id, second.id]
        assert results[0].score == pytest.approx(1.0, abs=1e-3)
        assert results[1].score == pytest.approx(0.0, abs=1e-3)
    finally:
        index.close()
        _drop(table)


def test_factory_builds_postgres_index(monkeypatch):
    monkeypatch.setenv("MINI_RAG_VECTOR_STORE", "postgres")
    monkeypatch.setenv("MINI_RAG_POSTGRES_URL", URL)
    monkeypatch.setenv("MINI_RAG_POSTGRES_TABLE", "mini_rag_factory")

    index = build_vector_store(VectorStoreConfig.from_env())

    assert isinstance(index, PostgresIndex)
    index.close()
