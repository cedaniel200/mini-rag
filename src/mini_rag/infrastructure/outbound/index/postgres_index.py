"""Índice vectorial sobre PostgreSQL con la extensión pgvector."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

try:
    import psycopg
    from pgvector import Vector
    from pgvector.psycopg import register_vector
    from psycopg import sql
    from psycopg.types.json import Jsonb
    from psycopg_pool import ConnectionPool
except ImportError as error:
    raise ImportError(
        "PostgreSQL no está instalado. Instálalo con `uv sync --extra postgres`."
    ) from error

from mini_rag.domain.models import (
    DEFAULT_SIMILARITY_METRIC,
    Chunk,
    RetrievedChunk,
    SimilarityMetric,
)
from mini_rag.domain.ports import ChunkIndex
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record
from mini_rag.infrastructure.outbound.index.config import similarity_metric_from_env

DEFAULT_POSTGRES_TABLE = "mini_rag_chunks"
DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 10
MAX_VECTOR_HNSW_DIMENSION = 2000
MAX_HALFVEC_HNSW_DIMENSION = 4000
_MAX_IDENTIFIER_BYTES = 63
_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOGGER = logging.getLogger("mini_rag.postgres")
IndexKind = Literal["vector", "halfvec", "none"]


def index_kind_for_dimension(dimension: int) -> IndexKind:
    """Elige la estrategia de índice HNSW según la dimensión del embedding.

    pgvector indexa ``vector`` hasta 2000 dimensiones y ``halfvec`` hasta 4000.
    Por encima de 4000 no existe índice ANN y la búsqueda es exacta.
    """
    if dimension < 1:
        raise ValueError("la dimensión del vector debe ser al menos 1")
    if dimension <= MAX_VECTOR_HNSW_DIMENSION:
        return "vector"
    if dimension <= MAX_HALFVEC_HNSW_DIMENSION:
        return "halfvec"
    return "none"


def short_identifier(name: str) -> str:
    """Acorta un identificador de PostgreSQL a 63 bytes con un hash determinista."""
    encoded = name.encode("utf-8")
    if len(encoded) <= _MAX_IDENTIFIER_BYTES:
        return name
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    prefix_bytes = _MAX_IDENTIFIER_BYTES - len(digest) - 1
    prefix = encoded[:prefix_bytes].decode("utf-8", errors="ignore")
    return f"{prefix}_{digest}"


@dataclass(frozen=True, slots=True)
class PostgresVectorStoreConfig:
    """Conexión a PostgreSQL con pgvector, tabla y pool de conexiones."""

    url: str | None = None
    table: str = DEFAULT_POSTGRES_TABLE
    pool_min_size: int = DEFAULT_POOL_MIN_SIZE
    pool_max_size: int = DEFAULT_POOL_MAX_SIZE
    metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC

    def __post_init__(self) -> None:
        if not _TABLE_NAME.match(self.table):
            raise ValueError("el nombre de la tabla de PostgreSQL no es válido")
        if self.pool_min_size < 1:
            raise ValueError("el tamaño mínimo del pool de PostgreSQL debe ser al menos 1")
        if self.pool_max_size < self.pool_min_size:
            raise ValueError(
                "el tamaño máximo del pool de PostgreSQL no puede ser menor que el mínimo"
            )

    @classmethod
    def from_env(cls) -> PostgresVectorStoreConfig:
        return cls(
            url=_env("MINI_RAG_POSTGRES_URL") or None,
            table=_env("MINI_RAG_POSTGRES_TABLE") or DEFAULT_POSTGRES_TABLE,
            pool_min_size=_env_int("MINI_RAG_POSTGRES_POOL_MIN_SIZE", DEFAULT_POOL_MIN_SIZE),
            pool_max_size=_env_int("MINI_RAG_POSTGRES_POOL_MAX_SIZE", DEFAULT_POOL_MAX_SIZE),
            metric=similarity_metric_from_env(),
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
        setup = psycopg.connect(config.url, autocommit=True)
        try:
            setup.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            setup.close()
        pool = ConnectionPool(
            config.url,
            min_size=config.pool_min_size,
            max_size=config.pool_max_size,
            kwargs={"autocommit": True},
            configure=register_vector,
            name="mini-rag",
        )
        try:
            pool.wait()
        except Exception:
            pool.close()
            raise
    except psycopg.Error as error:
        raise ValueError(f"no se pudo preparar PostgreSQL: {error}") from error
    return PostgresIndex(pool, table=config.table, metric=config.metric)


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} debe ser un entero") from None


class PostgresIndex:
    """``ChunkIndex`` sobre una tabla con columna ``vector`` de pgvector."""

    def __init__(
        self,
        pool: ConnectionPool,
        table: str = DEFAULT_POSTGRES_TABLE,
        metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC,
    ) -> None:
        self._pool = pool
        self._metric = metric
        self._table_name = short_identifier(table)
        self._staging_name = short_identifier(f"{self._table_name}__new")
        self._index_name = short_identifier(f"{self._table_name}_hnsw")
        self._staging_index_name = short_identifier(f"{self._table_name}_hnsw_staging")
        self._lock_key = f"mini_rag:postgres:{self._table_name}"
        self._table = sql.Identifier(self._table_name)
        self._staging = sql.Identifier(self._staging_name)

    def replace(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        _validate_metric(self._metric)
        chunk_list = list(chunks)
        vector_list = [[float(value) for value in vector] for vector in vectors]
        if len(chunk_list) != len(vector_list):
            raise ValueError("cada fragmento necesita exactamente un vector")
        if not chunk_list:
            with self._pool.connection() as connection, connection.transaction():
                self._acquire_replace_lock(connection)
                connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
                connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._staging))
            return

        dimension = len(vector_list[0])
        if dimension == 0 or any(len(vector) != dimension for vector in vector_list):
            raise ValueError("todos los vectores deben tener la misma dimensión")

        rows = [
            (chunk.id, Jsonb(chunk_to_record(chunk)), Vector(vector))
            for chunk, vector in zip(chunk_list, vector_list, strict=True)
        ]
        index_kind = index_kind_for_dimension(dimension)
        if index_kind == "none":
            _LOGGER.warning(
                "dimensión %s mayor que %s: pgvector no admite índice HNSW; "
                "la tabla %s usará búsqueda exacta",
                dimension,
                MAX_HALFVEC_HNSW_DIMENSION,
                self._table_name,
            )

        with self._pool.connection() as connection, connection.transaction():
            self._acquire_replace_lock(connection)
            self._build_staging(connection, dimension, rows)
            if index_kind != "none":
                self._create_hnsw_index(connection, dimension, index_kind)
            connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            connection.execute(
                sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                    self._staging, sql.Identifier(self._table_name)
                )
            )
            if index_kind != "none":
                connection.execute(
                    sql.SQL("ALTER INDEX {} RENAME TO {}").format(
                        sql.Identifier(self._staging_index_name),
                        sql.Identifier(self._index_name),
                    )
                )

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        _validate_metric(self._metric)
        query = [float(value) for value in vector]
        with self._pool.connection() as connection:
            if limit <= 0 or not self._table_exists(connection):
                return []
            dimension = connection.execute(
                sql.SQL("SELECT vector_dims(embedding) FROM {} LIMIT 1").format(self._table)
            ).fetchone()
            if dimension is None:
                return []
            size = dimension[0]
            if len(query) != size:
                raise ValueError("la dimensión del vector no coincide con la del índice")
            if not any(query):
                return []

            vector_param = Vector(query)
            embedding, query_value = _distance_expressions(size)
            distance, score = _distance_expression(self._metric, embedding, query_value)
            rows = connection.execute(
                sql.SQL(
                    "SELECT record, {score} AS score FROM {table} ORDER BY {distance} LIMIT %s"
                ).format(score=score, table=self._table, distance=distance),
                (vector_param, vector_param, limit),
            ).fetchall()
        return [
            RetrievedChunk(chunk=chunk_from_record(record), score=float(score))
            for record, score in rows
        ]

    def _acquire_replace_lock(self, connection: psycopg.Connection) -> None:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (self._lock_key,))

    def _build_staging(
        self,
        connection: psycopg.Connection,
        dimension: int,
        rows: Sequence[tuple[str, Jsonb, Vector]],
    ) -> None:
        connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._staging))
        connection.execute(
            sql.SQL(
                "CREATE TABLE {} ("
                "id text PRIMARY KEY, "
                "record jsonb NOT NULL, "
                "embedding vector({}) NOT NULL"
                ")"
            ).format(self._staging, sql.SQL(str(dimension)))
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                sql.SQL("INSERT INTO {} (id, record, embedding) VALUES (%s, %s, %s)").format(
                    self._staging
                ),
                rows,
            )

    def _create_hnsw_index(
        self, connection: psycopg.Connection, dimension: int, index_kind: IndexKind
    ) -> None:
        if index_kind == "vector":
            opclass = _hnsw_opclass(self._metric, halfvec=False)
            connection.execute(
                sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding {})").format(
                    sql.Identifier(self._staging_index_name),
                    self._staging,
                    sql.SQL(opclass),
                )
            )
            return
        opclass = _hnsw_opclass(self._metric, halfvec=True)
        connection.execute(
            sql.SQL("CREATE INDEX {} ON {} USING hnsw ((embedding::halfvec({})) {})").format(
                sql.Identifier(self._staging_index_name),
                self._staging,
                sql.SQL(str(dimension)),
                sql.SQL(opclass),
            )
        )

    def ping(self) -> None:
        """Comprueba que PostgreSQL responde ejecutando una consulta trivial."""
        with self._pool.connection() as connection:
            connection.execute("SELECT 1").fetchone()

    def close(self) -> None:
        """Cierra el pool de conexiones de PostgreSQL."""
        self._pool.close()

    def _table_exists(self, connection: psycopg.Connection) -> bool:
        row = connection.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (self._table_name,),
        ).fetchone()
        return row is not None


def _validate_metric(metric: SimilarityMetric) -> None:
    """Falla temprano si la métrica no está soportada por el adaptador."""
    _hnsw_opclass(metric, halfvec=False)


def _hnsw_opclass(metric: SimilarityMetric, halfvec: bool) -> str:
    """Opclass HNSW de pgvector según la métrica y el tipo de índice."""
    if metric == SimilarityMetric.COSINE:
        return "halfvec_cosine_ops" if halfvec else "vector_cosine_ops"
    raise ValueError(_unsupported_metric_message(metric))


def _distance_expression(
    metric: SimilarityMetric,
    embedding: sql.Composable,
    query: sql.Composable,
) -> tuple[sql.Composable, sql.Composable]:
    """Expresión de distancia para ``ORDER BY`` y su conversión a score."""
    if metric == SimilarityMetric.COSINE:
        distance = sql.SQL("{} <=> {}").format(embedding, query)
        return distance, sql.SQL("1 - ({})").format(distance)
    raise ValueError(_unsupported_metric_message(metric))


def _unsupported_metric_message(metric: SimilarityMetric) -> str:
    name = metric.value if isinstance(metric, SimilarityMetric) else metric
    return (
        f"métrica no soportada por el índice postgres: {name!r}; "
        f"soportadas: {SimilarityMetric.COSINE.value}"
    )


def _distance_expressions(dimension: int) -> tuple[sql.Composable, sql.Composable]:
    """Expresiones de distancia que reproducen el índice HNSW para la dimensión.

    Con ``halfvec`` la búsqueda debe usar la misma expresión que el índice para
    que PostgreSQL lo utilice; con ``vector`` o búsqueda exacta no hay cast.
    """
    if index_kind_for_dimension(dimension) != "halfvec":
        return sql.SQL("embedding"), sql.SQL("%s")
    dimension_sql = sql.SQL(str(dimension))
    return (
        sql.SQL("(embedding::halfvec({}))").format(dimension_sql),
        sql.SQL("(%s::halfvec({}))").format(dimension_sql),
    )
