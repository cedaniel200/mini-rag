import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from mini_rag.domain.models import Chunk, SimilarityMetric

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient, models  # noqa: E402

from mini_rag.infrastructure.outbound.index.codec import chunk_to_record  # noqa: E402
from mini_rag.infrastructure.outbound.index.qdrant_index import (  # noqa: E402
    QdrantIndex,
    QdrantIndexConfig,
    create_index,
)


def test_persists_in_local_mode(tmp_path: Path):
    folder = tmp_path / "qdrant"
    chunk = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")
    first = QdrantIndex(QdrantClient(path=str(folder)), collection="test")
    first.replace([chunk], [[1.0, 0.0]])
    first.close()

    second = QdrantIndex(QdrantClient(path=str(folder)), collection="test")
    results = second.search([1.0, 0.0], limit=1)
    second.close()

    assert [result.chunk.id for result in results] == [chunk.id]


def test_search_without_collection_returns_empty():
    client = QdrantClient(":memory:")
    index = QdrantIndex(client, collection="missing")

    assert index.search([1.0, 0.0], limit=3) == []


def test_replace_swaps_alias_and_removes_old_collections():
    client = QdrantClient(":memory:")
    index = QdrantIndex(client, collection="docs")
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto uno.")
    second = Chunk.from_text(source="doc.md", section="Dos", text="Texto dos.")

    index.replace([first], [[1.0, 0.0]])
    first_target = client.get_aliases().aliases[0].collection_name
    index.replace([second], [[0.0, 1.0]])

    collections = [item.name for item in client.get_collections().collections]
    aliases = client.get_aliases().aliases
    results = index.search([0.0, 1.0], limit=5)

    assert len(collections) == 1
    assert collections[0].startswith("docs__")
    assert collections[0] != first_target
    assert [(alias.alias_name, alias.collection_name) for alias in aliases] == [
        ("docs", collections[0])
    ]
    assert [result.chunk.id for result in results] == [second.id]


def test_replace_uploads_points_in_small_batches_with_configured_hnsw():
    client = QdrantClient(":memory:")
    index = QdrantIndex(
        client,
        collection="tuned",
        batch_size=2,
        max_retries=0,
        hnsw_m=24,
        hnsw_ef_construct=120,
    )
    chunks = [
        Chunk.from_text(source="doc.md", section=f"S{number}", text=f"Texto {number}.")
        for number in range(5)
    ]
    vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]]
    with (
        patch.object(client, "create_collection", wraps=client.create_collection) as create,
        patch.object(client, "upload_points", wraps=client.upload_points) as upload,
    ):
        index.replace(chunks, vectors)

    hnsw = create.call_args.kwargs["hnsw_config"]
    assert hnsw.m == 24
    assert hnsw.ef_construct == 120
    assert upload.call_args.kwargs["batch_size"] == 2
    assert upload.call_args.kwargs["max_retries"] == 0
    assert upload.call_args.kwargs["wait"] is True
    results = index.search([1.0, 0.0], limit=10)
    assert {result.chunk.id for result in results} == {chunk.id for chunk in chunks}


def test_replace_can_change_dimension():
    client = QdrantClient(":memory:")
    index = QdrantIndex(client, collection="dims")
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")
    second = Chunk.from_text(source="doc.md", section="Dos", text="Otro.")

    index.replace([first], [[1.0, 0.0]])
    index.replace([second], [[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="la dimensión del vector no coincide con la del índice"):
        index.search([1.0, 0.0], limit=1)
    results = index.search([1.0, 0.0, 0.0], limit=1)

    assert [result.chunk.id for result in results] == [second.id]


def test_empty_replace_cleans_alias_and_collections():
    client = QdrantClient(":memory:")
    index = QdrantIndex(client, collection="empty")
    chunk = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")

    index.replace([chunk], [[1.0, 0.0]])
    index.replace([], [])

    assert client.get_collections().collections == []
    assert client.get_aliases().aliases == []
    assert index.search([1.0, 0.0], limit=1) == []


def test_replace_migrates_legacy_real_collection_to_alias():
    client = QdrantClient(":memory:")
    legacy = Chunk.from_text(source="doc.md", section="Viejo", text="Texto viejo.")
    fresh = Chunk.from_text(source="doc.md", section="Nuevo", text="Texto nuevo.")
    client.create_collection(
        collection_name="legacy",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        collection_name="legacy",
        points=[
            models.PointStruct(
                id="00000000-0000-0000-0000-000000000001",
                vector=[1.0, 0.0],
                payload=chunk_to_record(legacy),
            )
        ],
        wait=True,
    )
    index = QdrantIndex(client, collection="legacy")

    assert [result.chunk.id for result in index.search([1.0, 0.0], limit=1)] == [legacy.id]

    index.replace([fresh], [[0.0, 1.0]])

    collections = [item.name for item in client.get_collections().collections]
    aliases = client.get_aliases().aliases
    results = index.search([0.0, 1.0], limit=1)

    assert "legacy" not in collections
    assert len(collections) == 1 and collections[0].startswith("legacy__")
    assert [(alias.alias_name, alias.collection_name) for alias in aliases] == [
        ("legacy", collections[0])
    ]
    assert [result.chunk.id for result in results] == [fresh.id]


def test_local_index_can_be_shared_between_threads(tmp_path: Path):
    folder = tmp_path / "qdrant"
    index = create_index(QdrantIndexConfig(path=folder, collection="threads"))
    index.ping()
    initial = Chunk.from_text(source="doc.md", section="Inicio", text="Texto inicial.")
    index.replace([initial], [[1.0, 0.0]])
    barrier = threading.Barrier(2)

    def writer() -> None:
        barrier.wait()
        for number in range(5):
            chunk = Chunk.from_text(source="doc.md", section=f"S{number}", text=f"Texto {number}.")
            index.replace([chunk], [[1.0, 0.0]])

    def reader() -> None:
        barrier.wait()
        for _ in range(10):
            assert index.search([1.0, 0.0], limit=1)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(writer), executor.submit(reader)]
        for future in futures:
            future.result()

    results = index.search([1.0, 0.0], limit=1)
    index.close()

    assert [result.chunk.section for result in results] == ["S4"]


def test_unsupported_metric_raises_a_clear_error_on_construction():
    client = QdrantClient(":memory:")

    with pytest.raises(ValueError) as error:
        QdrantIndex(client, collection="metrics", metric=cast(SimilarityMetric, "dot"))

    message = str(error.value)
    assert "qdrant" in message
    assert "cosine" in message
    assert "dot" in message
