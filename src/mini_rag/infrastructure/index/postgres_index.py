"""Índice vectorial sobre PostgreSQL con la extensión pgvector."""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from pgvector import Vector
from psycopg import sql
from psycopg.types.json import Jsonb

from mini_rag.domain.models import Chunk, RetrievedChunk
from mini_rag.infrastructure.index.codec import chunk_from_record, chunk_to_record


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
