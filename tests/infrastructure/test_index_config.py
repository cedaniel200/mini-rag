from pathlib import Path

import pytest

from mini_rag.infrastructure.index.config import (
    NumpyIndexConfig,
    QdrantIndexConfig,
    VectorStoreConfig,
)
from mini_rag.infrastructure.index.factory import build_vector_store
from mini_rag.infrastructure.index.numpy_index import NumpyIndex


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "MINI_RAG_VECTOR_STORE",
        "MINI_RAG_INDEX_DIR",
        "MINI_RAG_QDRANT_PATH",
        "MINI_RAG_QDRANT_URL",
        "MINI_RAG_QDRANT_API_KEY",
        "MINI_RAG_QDRANT_COLLECTION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_to_numpy(monkeypatch):
    monkeypatch.delenv("MINI_RAG_VECTOR_STORE", raising=False)

    config = VectorStoreConfig.from_env()

    assert config.store == "numpy"
    assert config.manifest_dir == Path("index")
    assert config.fingerprint() == "numpy"


def test_reads_qdrant_from_the_environment(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MINI_RAG_VECTOR_STORE", " QDRANT ")
    monkeypatch.setenv("MINI_RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("MINI_RAG_QDRANT_COLLECTION", "miproyecto")

    config = VectorStoreConfig.from_env()

    assert config.store == "qdrant"
    assert config.qdrant.path == tmp_path / "qdrant"
    assert config.qdrant.url is None
    assert config.fingerprint() == f"qdrant:{tmp_path / 'qdrant'}:miproyecto"


def test_qdrant_url_disables_local_path(monkeypatch):
    monkeypatch.setenv("MINI_RAG_QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("MINI_RAG_QDRANT_API_KEY", "clave")

    config = QdrantIndexConfig.from_env()

    assert config.url == "http://localhost:6333"
    assert config.api_key == "clave"
    assert config.path is None


def test_qdrant_rejects_url_and_path_together(tmp_path: Path):
    with pytest.raises(ValueError):
        QdrantIndexConfig(path=tmp_path, url="http://localhost:6333")


def _config(store: str, tmp_path: Path) -> VectorStoreConfig:
    return VectorStoreConfig(
        store=store,
        numpy=NumpyIndexConfig(tmp_path / "index"),
        qdrant=QdrantIndexConfig(path=tmp_path / "qdrant"),
    )


def test_builds_numpy(tmp_path: Path):
    assert isinstance(build_vector_store(_config("numpy", tmp_path)), NumpyIndex)


def test_builds_qdrant(tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.index.qdrant_index import QdrantIndex

    index = build_vector_store(_config("qdrant", tmp_path))

    assert isinstance(index, QdrantIndex)
    index.close()


def test_rejects_an_unknown_store(tmp_path: Path):
    with pytest.raises(ValueError, match="numpy"):
        build_vector_store(_config("otro", tmp_path))
