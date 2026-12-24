import pytest

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("psycopg_pool")

from mini_rag.infrastructure.outbound.index.postgres_index import (  # noqa: E402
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
