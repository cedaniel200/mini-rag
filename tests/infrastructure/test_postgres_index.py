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


def test_factory_builds_postgres_index(monkeypatch):
    monkeypatch.setenv("MINI_RAG_VECTOR_STORE", "postgres")
    monkeypatch.setenv("MINI_RAG_POSTGRES_URL", URL)
    monkeypatch.setenv("MINI_RAG_POSTGRES_TABLE", "mini_rag_factory")

    index = build_vector_store(VectorStoreConfig.from_env())

    assert isinstance(index, PostgresIndex)
    index.close()
