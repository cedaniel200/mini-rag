import os
import time
import uuid
from collections.abc import Iterator

import pytest

from mini_rag.domain.models import Chunk

URL = os.getenv("MINI_RAG_TEST_QDRANT_URL")
if not URL:
    pytest.skip("MINI_RAG_TEST_QDRANT_URL no está definida", allow_module_level=True)

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient, models  # noqa: E402

from mini_rag.infrastructure.outbound.index.qdrant_index import (  # noqa: E402
    QdrantIndex,
    QdrantIndexConfig,
    create_index,
)


def _wait_for_qdrant(timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            client = QdrantClient(url=URL, timeout=2)
            try:
                client.get_collections()
            finally:
                client.close()
            return
        except Exception as error:  # noqa: BLE001
            last_error = error
            time.sleep(0.5)
    raise RuntimeError(f"Qdrant no respondió en {timeout}s: {last_error}")


@pytest.fixture(scope="module", autouse=True)
def _qdrant_available() -> None:
    _wait_for_qdrant()


@pytest.fixture
def collection() -> Iterator[str]:
    name = f"mini_rag_remote_{uuid.uuid4().hex[:12]}"
    yield name
    _cleanup(name)


def _cleanup(collection: str) -> None:
    client = QdrantClient(url=URL, timeout=5)
    try:
        for alias in client.get_aliases().aliases:
            if alias.alias_name == collection:
                client.update_collection_aliases(
                    [
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(alias_name=collection)
                        )
                    ]
                )
        for item in client.get_collections().collections:
            if item.name == collection or item.name.startswith(f"{collection}__"):
                client.delete_collection(item.name)
    finally:
        client.close()


def _chunk(section: str) -> Chunk:
    return Chunk.from_text(source="doc.md", section=section, text=f"Texto {section}.")


def _collection_state(
    collection: str,
) -> tuple[list[str], list[tuple[str, str]], models.CollectionInfo | None, int]:
    client = QdrantClient(url=URL, timeout=5)
    try:
        names = [item.name for item in client.get_collections().collections]
        aliases = [
            (alias.alias_name, alias.collection_name)
            for alias in client.get_aliases().aliases
            if alias.alias_name == collection
        ]
        info = client.get_collection(collection) if aliases else None
        count = client.count(collection_name=collection, exact=True).count if aliases else 0
        return names, aliases, info, count
    finally:
        client.close()


def test_create_index_pings_and_searches_without_collection(collection: str):
    index = create_index(QdrantIndexConfig(url=URL, collection=collection))

    try:
        assert isinstance(index, QdrantIndex)
        index.ping()
        assert index.search([1.0, 0.0], limit=3) == []
    finally:
        index.close()


def test_replace_uploads_batches_and_applies_hnsw_config(collection: str):
    index = create_index(
        QdrantIndexConfig(
            url=URL,
            collection=collection,
            batch_size=2,
            max_retries=1,
            hnsw_m=24,
            hnsw_ef_construct=120,
        )
    )
    chunks = [_chunk(f"S{number}") for number in range(5)]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ]

    try:
        index.replace(chunks, vectors)
        results = index.search([1.0, 0.0, 0.0], limit=10)
        names, aliases, info, count = _collection_state(collection)

        assert len(aliases) == 1
        assert info is not None
        assert info.config.hnsw_config.m == 24
        assert info.config.hnsw_config.ef_construct == 120
        assert count == len(chunks)
        assert [name for name in names if name.startswith(f"{collection}__")] == [aliases[0][1]]
        assert {result.chunk.id for result in results} == {chunk.id for chunk in chunks}
        assert results[0].chunk.id == chunks[0].id
    finally:
        index.close()


def test_second_replace_swaps_alias_and_removes_old_collections(collection: str):
    index = create_index(QdrantIndexConfig(url=URL, collection=collection, batch_size=2))
    first = _chunk("Uno")
    second = _chunk("Dos")

    try:
        index.replace([first], [[1.0, 0.0]])
        _, first_aliases, _, _ = _collection_state(collection)
        first_target = first_aliases[0][1]

        index.replace([second], [[0.0, 1.0]])
        names, aliases, _, _ = _collection_state(collection)
        results = index.search([0.0, 1.0], limit=5)

        physical = [name for name in names if name.startswith(f"{collection}__")]
        assert len(physical) == 1
        assert physical[0] != first_target
        assert aliases == [(collection, physical[0])]
        assert [result.chunk.id for result in results] == [second.id]
    finally:
        index.close()


def test_empty_replace_cleans_alias_and_collections(collection: str):
    index = create_index(QdrantIndexConfig(url=URL, collection=collection))
    chunk = _chunk("Uno")

    try:
        index.replace([chunk], [[1.0, 0.0]])
        index.replace([], [])
        names, aliases, _, _ = _collection_state(collection)

        assert [
            name for name in names if name == collection or name.startswith(f"{collection}__")
        ] == []
        assert aliases == []
        assert index.search([1.0, 0.0], limit=1) == []
    finally:
        index.close()


def test_replace_can_change_dimension(collection: str):
    index = create_index(QdrantIndexConfig(url=URL, collection=collection))
    first = _chunk("Uno")
    second = _chunk("Dos")

    try:
        index.replace([first], [[1.0, 0.0]])
        index.replace([second], [[1.0, 0.0, 0.0]])

        with pytest.raises(
            ValueError, match="la dimensión del vector no coincide con la del índice"
        ):
            index.search([1.0, 0.0], limit=1)
        results = index.search([1.0, 0.0, 0.0], limit=1)

        assert [result.chunk.id for result in results] == [second.id]
    finally:
        index.close()
