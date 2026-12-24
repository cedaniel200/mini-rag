from typing import cast

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("psycopg_pool")

from mini_rag.domain.models import SimilarityMetric  # noqa: E402
from mini_rag.infrastructure.outbound.index.postgres_index import (  # noqa: E402
    PostgresIndex,
    _distance_expression,
    _hnsw_opclass,
    index_kind_for_dimension,
    short_identifier,
)


@pytest.mark.parametrize(
    ("dimension", "expected"),
    [(1, "vector"), (2000, "vector"), (2001, "halfvec"), (4000, "halfvec"), (4001, "none")],
)
def test_index_kind_for_dimension(dimension: int, expected: str):
    assert index_kind_for_dimension(dimension) == expected


def test_index_kind_rejects_non_positive_dimension():
    with pytest.raises(ValueError):
        index_kind_for_dimension(0)


def test_short_identifier_keeps_short_names_and_shortens_long_ones():
    assert short_identifier("mini_rag_chunks") == "mini_rag_chunks"

    long_name = "tabla_" + "x" * 80
    shortened = short_identifier(long_name)

    assert len(shortened.encode("utf-8")) <= 63
    assert shortened != long_name
    assert shortened == short_identifier(long_name)


def test_hnsw_opclass_uses_cosine_by_default_and_rejects_other_metrics():
    assert _hnsw_opclass(SimilarityMetric.COSINE, halfvec=False) == "vector_cosine_ops"
    assert _hnsw_opclass(SimilarityMetric.COSINE, halfvec=True) == "halfvec_cosine_ops"

    with pytest.raises(ValueError) as error:
        _hnsw_opclass(cast(SimilarityMetric, "dot"), halfvec=False)

    message = str(error.value)
    assert "postgres" in message
    assert "cosine" in message
    assert "dot" in message


def test_distance_expression_uses_cosine_by_default_and_rejects_other_metrics():
    from psycopg import sql

    distance, score = _distance_expression(
        SimilarityMetric.COSINE, sql.SQL("embedding"), sql.SQL("%s")
    )

    assert distance.as_string(None) == "embedding <=> %s"
    assert score.as_string(None) == "1 - (embedding <=> %s)"

    with pytest.raises(ValueError, match="postgres"):
        _distance_expression(cast(SimilarityMetric, "dot"), sql.SQL("embedding"), sql.SQL("%s"))


def test_index_rejects_an_unsupported_metric_before_touching_the_database():
    index = PostgresIndex(None, metric=cast(SimilarityMetric, "dot"))

    with pytest.raises(ValueError, match="postgres"):
        index.replace([], [])
    with pytest.raises(ValueError, match="postgres"):
        index.search([1.0, 0.0], limit=1)
