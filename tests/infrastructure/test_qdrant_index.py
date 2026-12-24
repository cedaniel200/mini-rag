import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mini_rag.domain.models import Chunk

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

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
