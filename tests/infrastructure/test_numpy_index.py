from typing import cast

import pytest

from mini_rag.domain.models import Chunk, ContentPart, MediaRef, SimilarityMetric
from mini_rag.infrastructure.outbound.index.numpy_index import (
    NumpyIndex,
    NumpyIndexConfig,
    create_index,
)


def _chunk(section: str) -> Chunk:
    return Chunk.from_text(source="doc.md", section=section, text=f"texto de {section}")


def test_returns_best_match_first():
    index = NumpyIndex()
    index.replace([_chunk("A"), _chunk("B")], [[1.0, 0.0], [0.0, 1.0]])

    results = index.search([1.0, 0.0], limit=2)

    assert [result.chunk.section for result in results] == ["A", "B"]
    assert results[0].score == pytest.approx(1.0)


def test_respects_limit():
    index = NumpyIndex()
    index.replace([_chunk("A"), _chunk("B"), _chunk("C")], [[1, 0], [1, 1], [0, 1]])

    assert len(index.search([1.0, 0.0], limit=2)) == 2


def test_empty_index_returns_nothing():
    assert NumpyIndex().search([1.0, 0.0], limit=3) == []


def test_zero_vector_returns_nothing():
    index = NumpyIndex()
    index.replace([_chunk("A")], [[1.0, 0.0]])

    assert index.search([0.0, 0.0], limit=1) == []


def test_rejects_mismatched_dimensions():
    index = NumpyIndex()
    index.replace([_chunk("A")], [[1.0, 0.0]])

    with pytest.raises(ValueError):
        index.search([1.0, 0.0, 0.0], limit=1)


def test_rejects_more_chunks_than_vectors():
    index = NumpyIndex()

    with pytest.raises(ValueError):
        index.replace([_chunk("A"), _chunk("B")], [[1.0, 0.0]])


def test_replaces_the_previous_content():
    index = NumpyIndex()
    index.replace([_chunk("A")], [[1.0, 0.0]])
    index.replace([_chunk("B")], [[0.0, 1.0]])

    results = index.search([0.0, 1.0], limit=5)

    assert [result.chunk.section for result in results] == ["B"]


def test_round_trips_to_disk(tmp_path):
    path = tmp_path / "index"
    index = NumpyIndex(path)
    index.replace([_chunk("A")], [[1.0, 0.0]])

    loaded = NumpyIndex(path)
    results = loaded.search([1.0, 0.0], limit=1)

    assert [result.chunk.section for result in results] == ["A"]
    assert (path / "matrix.npy").exists()
    assert (path / "chunks.json").exists()


def test_existing_index_sees_changes_written_by_another_instance(tmp_path):
    path = tmp_path / "index"
    reader = NumpyIndex(path)
    writer = NumpyIndex(path)
    writer.replace([_chunk("A")], [[1.0, 0.0]])
    assert [result.chunk.section for result in reader.search([1.0, 0.0], limit=1)] == ["A"]

    longer = Chunk.from_text(
        source="doc.md", section="B", text="texto de B con bastante más contenido que A"
    )
    writer.replace([longer], [[0.0, 1.0]])

    results = reader.search([0.0, 1.0], limit=1)
    assert [result.chunk.section for result in results] == ["B"]


def test_round_trips_page_and_media_parts(tmp_path):
    path = tmp_path / "index"
    media = MediaRef(kind="image", mime_type="image/png", digest="abc", name="foto.png")
    chunk = Chunk(
        source="doc.pdf",
        section="Página 1",
        parts=(ContentPart.from_text("Descripción."), ContentPart.from_media(media)),
        page=1,
    )
    index = NumpyIndex(path)
    index.replace([chunk], [[1.0, 0.0]])

    result = NumpyIndex(path).search([1.0, 0.0], limit=1)[0]

    assert result.chunk.page == 1
    assert result.chunk.parts == chunk.parts
    assert result.chunk.id == chunk.id


def test_ping_is_a_noop_without_a_disk_path():
    NumpyIndex().ping()


def test_ping_fails_when_the_disk_index_is_not_available(tmp_path):
    index = NumpyIndex(tmp_path / "index")

    with pytest.raises(ValueError, match="no está disponible"):
        index.ping()


def test_ping_reloads_a_changed_index_and_reports_corruption(tmp_path):
    path = tmp_path / "index"
    writer = NumpyIndex(path)
    writer.replace([_chunk("A")], [[1.0, 0.0]])
    reader = NumpyIndex(path)
    (path / "chunks.json").write_text("no es json", encoding="utf-8")

    with pytest.raises(ValueError):
        reader.ping()


def test_uses_cosine_by_default_and_rejects_other_metrics(tmp_path):
    assert NumpyIndex().search([1.0, 0.0], limit=1) == []

    with pytest.raises(ValueError) as error:
        NumpyIndex(metric=cast(SimilarityMetric, "dot"))

    message = str(error.value)
    assert "numpy" in message
    assert "cosine" in message
    assert "dot" in message

    with pytest.raises(ValueError, match="numpy"):
        create_index(NumpyIndexConfig(path=tmp_path, metric=cast(SimilarityMetric, "dot")))
