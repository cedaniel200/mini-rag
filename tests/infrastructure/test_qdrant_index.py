from pathlib import Path

import pytest

from mini_rag.domain.models import Chunk

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndex  # noqa: E402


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
