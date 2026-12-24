"""Índice vectorial sobre PostgreSQL con la extensión pgvector."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

try:
    import psycopg
    from pgvector import Vector
    from pgvector.psycopg import register_vector
    from psycopg import sql
    from psycopg.types.json import Jsonb
except ImportError as error:
    raise ImportError(
        "PostgreSQL no está instalado. Instálalo con `uv sync --extra postgres`."
    ) from error

from mini_rag.domain.models import Chunk, RetrievedChunk
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record

DEFAULT_POSTGRES_TABLE = "mini_rag_chunks"
_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class PostgresVectorStoreConfig:
    """Conexión a PostgreSQL con pgvector y tabla de fragmentos."""

    url: str | None = None
    table: str = DEFAULT_POSTGRES_TABLE

    def __post_init__(self) -> None:
        if not _TABLE_NAME.match(self.table):
            raise ValueError("el nombre de la tabla de PostgreSQL no es válido")

    @classmethod
    def from_env(cls) -> PostgresVectorStoreConfig:
        return cls(
            url=_env("MINI_RAG_POSTGRES_URL") or None,
            table=_env("MINI_RAG_POSTGRES_TABLE") or DEFAULT_POSTGRES_TABLE,
        )

    def fingerprint(self) -> str:
        if not self.url:
            return f"postgres:{self.table}"
        digest = hashlib.sha256(self.url.encode()).hexdigest()[:12]
        return f"postgres:{self.table}:{digest}"


def config_from_env() -> PostgresVectorStoreConfig:
    return PostgresVectorStoreConfig.from_env()


def create_index(config: PostgresVectorStoreConfig) -> ChunkIndex:
    if not config.url:
        raise ValueError("MINI_RAG_POSTGRES_URL no está definida")
    try:
        connection = psycopg.connect(config.url, autocommit=True)
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(connection)
    except psycopg.Error as error:
        raise ValueError(f"no se pudo preparar PostgreSQL: {error}") from error
    return PostgresIndex(connection, table=config.table)


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


class PostgresIndex:
    """``ChunkIndex`` sobre una tabla con columna ``vector`` de pgvector."""

    def __init__(self, connection: psycopg.Connection, table: str = "mini_rag_chunks") -> None:
        self._connection = connection
        self._table_name = table
        self._table = sql.Identifier(table)

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        chunk_list = list(chunks)
        vector_list = [[float(value) for value in vector] for vector in vectors]
        if len(chunk_list) != len(vector_list):
            raise ValueError("cada fragmento necesita exactamente un vector")
        if not chunk_list:
            with self._connection.transaction():
                self._connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            return

        dimension = len(vector_list[0])
        if dimension == 0 or any(len(vector) != dimension for vector in vector_list):
            raise ValueError("todos los vectores deben tener la misma dimensión")

        with self._connection.transaction():
            self._connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            self._connection.execute(
                sql.SQL(
                    "CREATE TABLE {} ("
                    "id text PRIMARY KEY, "
                    "record jsonb NOT NULL, "
                    "embedding vector({}) NOT NULL"
                    ")"
                ).format(self._table, sql.SQL(str(dimension)))
            )
            rows = [
                (chunk.id, Jsonb(chunk_to_record(chunk)), Vector(vector))
                for chunk, vector in zip(chunk_list, vector_list, strict=True)
            ]
            with self._connection.cursor() as cursor:
                cursor.executemany(
                    sql.SQL("INSERT INTO {} (id, record, embedding) VALUES (%s, %s, %s)").format(
                        self._table
                    ),
                    rows,
                )

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        query = [float(value) for value in vector]
        if limit <= 0 or not self._table_exists():
            return []
        dimension = self._connection.execute(
            sql.SQL("SELECT vector_dims(embedding) FROM {} LIMIT 1").format(self._table)
        ).fetchone()
        if dimension is None:
            return []
        if len(query) != dimension[0]:
            raise ValueError("la dimensión del vector no coincide con la del índice")
        if not any(query):
            return []

        vector_param = Vector(query)
        rows = self._connection.execute(
            sql.SQL(
                "SELECT record, 1 - (embedding <=> %s) AS score "
                "FROM {} ORDER BY embedding <=> %s LIMIT %s"
            ).format(self._table),
            (vector_param, vector_param, limit),
        ).fetchall()
        return [
            RetrievedChunk(chunk=chunk_from_record(record), score=float(score))
            for record, score in rows
        ]

    def close(self) -> None:
        """Cierra la conexión de PostgreSQL."""
        self._connection.close()

    def _table_exists(self) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (self._table_name,),
        ).fetchone()
        return row is not None
