from pathlib import Path

import pytest

from mini_rag.domain.models import SimilarityMetric
from mini_rag.infrastructure.outbound.index.config import ManifestConfig, VectorStoreConfig
from mini_rag.infrastructure.outbound.index.factory import build_vector_store
from mini_rag.infrastructure.outbound.index.numpy_index import NumpyIndex, NumpyIndexConfig
from mini_rag.infrastructure.outbound.index.registry import store_names


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "MINI_RAG_VECTOR_STORE",
        "MINI_RAG_INDEX_DIR",
        "MINI_RAG_MANIFEST_DIR",
        "MINI_RAG_QDRANT_PATH",
        "MINI_RAG_QDRANT_URL",
        "MINI_RAG_QDRANT_API_KEY",
        "MINI_RAG_QDRANT_COLLECTION",
        "MINI_RAG_QDRANT_BATCH_SIZE",
        "MINI_RAG_QDRANT_MAX_RETRIES",
        "MINI_RAG_QDRANT_TIMEOUT",
        "MINI_RAG_QDRANT_HNSW_M",
        "MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT",
        "MINI_RAG_POSTGRES_URL",
        "MINI_RAG_POSTGRES_TABLE",
        "MINI_RAG_POSTGRES_POOL_MIN_SIZE",
        "MINI_RAG_POSTGRES_POOL_MAX_SIZE",
        "MINI_RAG_POSTGRES_HNSW_M",
        "MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION",
        "MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS",
        "MINI_RAG_EMBEDDING_METRIC",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_to_numpy(monkeypatch):
    monkeypatch.delenv("MINI_RAG_VECTOR_STORE", raising=False)

    config = VectorStoreConfig.from_env()

    assert config.store == "numpy"
    assert config.fingerprint() == "numpy"


def test_registry_lists_the_three_stores():
    assert store_names() == ("numpy", "qdrant", "postgres")


def test_manifest_dir_defaults_to_index(monkeypatch):
    monkeypatch.delenv("MINI_RAG_MANIFEST_DIR", raising=False)

    assert ManifestConfig.from_env().directory == Path("index")


def test_numpy_metric_defaults_to_cosine_and_reads_the_environment(monkeypatch):
    assert NumpyIndexConfig.from_env().metric is SimilarityMetric.COSINE

    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", " Cosine ")

    assert NumpyIndexConfig.from_env().metric is SimilarityMetric.COSINE


def test_numpy_rejects_an_unsupported_metric(monkeypatch):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", "dot")

    with pytest.raises(ValueError) as error:
        NumpyIndexConfig.from_env()

    message = str(error.value)
    assert "MINI_RAG_EMBEDDING_METRIC" in message
    assert "cosine" in message
    assert "dot" in message


def test_manifest_dir_is_independent_of_numpy(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MINI_RAG_INDEX_DIR", str(tmp_path / "numpy"))
    monkeypatch.setenv("MINI_RAG_MANIFEST_DIR", str(tmp_path / "manifest"))

    assert NumpyIndexConfig.from_env().path == tmp_path / "numpy"
    assert ManifestConfig.from_env().directory == tmp_path / "manifest"


def test_reads_qdrant_from_the_environment(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    monkeypatch.setenv("MINI_RAG_VECTOR_STORE", " QDRANT ")
    monkeypatch.setenv("MINI_RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("MINI_RAG_QDRANT_COLLECTION", "miproyecto")

    config = VectorStoreConfig.from_env()

    assert config.store == "qdrant"
    assert config.fingerprint() == f"qdrant:{tmp_path / 'qdrant'}:miproyecto"


def test_qdrant_url_disables_local_path(monkeypatch):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv("MINI_RAG_QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("MINI_RAG_QDRANT_API_KEY", "clave")

    config = QdrantIndexConfig.from_env()

    assert config.url == "http://localhost:6333"
    assert config.api_key == "clave"
    assert config.path is None


def test_qdrant_rejects_url_and_path_together(tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    with pytest.raises(ValueError):
        QdrantIndexConfig(path=tmp_path, url="http://localhost:6333")


def test_qdrant_defaults(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    config = QdrantIndexConfig(path=tmp_path)
    env_config = QdrantIndexConfig.from_env()

    assert config.batch_size == 256
    assert config.max_retries == 3
    assert config.timeout == 5
    assert config.hnsw_m == 16
    assert config.hnsw_ef_construct == 100
    assert env_config.batch_size == 256
    assert env_config.max_retries == 3
    assert env_config.timeout == 5
    assert env_config.hnsw_m == 16
    assert env_config.hnsw_ef_construct == 100


def test_reads_qdrant_production_settings_from_the_environment(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv("MINI_RAG_QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("MINI_RAG_QDRANT_BATCH_SIZE", "128")
    monkeypatch.setenv("MINI_RAG_QDRANT_MAX_RETRIES", "5")
    monkeypatch.setenv("MINI_RAG_QDRANT_TIMEOUT", "15")
    monkeypatch.setenv("MINI_RAG_QDRANT_HNSW_M", "24")
    monkeypatch.setenv("MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT", "120")

    config = QdrantIndexConfig.from_env()

    assert config.batch_size == 128
    assert config.max_retries == 5
    assert config.timeout == 15
    assert config.hnsw_m == 24
    assert config.hnsw_ef_construct == 120


def test_qdrant_accepts_zero_max_retries(monkeypatch):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv("MINI_RAG_QDRANT_MAX_RETRIES", "0")

    assert QdrantIndexConfig.from_env().max_retries == 0


@pytest.mark.parametrize(
    "name, value",
    [
        ("MINI_RAG_QDRANT_BATCH_SIZE", "0"),
        ("MINI_RAG_QDRANT_MAX_RETRIES", "-1"),
        ("MINI_RAG_QDRANT_TIMEOUT", "0"),
        ("MINI_RAG_QDRANT_HNSW_M", "0"),
        ("MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT", "0"),
    ],
)
def test_qdrant_rejects_out_of_range_settings(monkeypatch, name, value):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        QdrantIndexConfig.from_env()


@pytest.mark.parametrize(
    "name",
    [
        "MINI_RAG_QDRANT_BATCH_SIZE",
        "MINI_RAG_QDRANT_MAX_RETRIES",
        "MINI_RAG_QDRANT_TIMEOUT",
        "MINI_RAG_QDRANT_HNSW_M",
        "MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT",
    ],
)
def test_qdrant_rejects_non_integer_settings(monkeypatch, name):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv(name, "dos")

    with pytest.raises(ValueError, match=name):
        QdrantIndexConfig.from_env()


def test_qdrant_rejects_an_invalid_timeout_in_the_constructor(tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    with pytest.raises(ValueError, match="MINI_RAG_QDRANT_TIMEOUT"):
        QdrantIndexConfig(path=tmp_path, timeout=0)


def test_qdrant_metric_defaults_to_cosine_and_reads_the_environment(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv("MINI_RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    assert QdrantIndexConfig.from_env().metric is SimilarityMetric.COSINE

    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", "cosine")
    assert QdrantIndexConfig.from_env().metric is SimilarityMetric.COSINE


def test_qdrant_rejects_an_unsupported_metric(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndexConfig

    monkeypatch.setenv("MINI_RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", "dot")

    with pytest.raises(ValueError) as error:
        QdrantIndexConfig.from_env()

    message = str(error.value)
    assert "MINI_RAG_EMBEDDING_METRIC" in message
    assert "cosine" in message
    assert "dot" in message


def test_builds_numpy(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MINI_RAG_INDEX_DIR", str(tmp_path / "index"))

    assert isinstance(build_vector_store(VectorStoreConfig(store="numpy")), NumpyIndex)


def test_builds_qdrant(monkeypatch, tmp_path: Path):
    pytest.importorskip("qdrant_client")
    from mini_rag.infrastructure.outbound.index.qdrant_index import QdrantIndex

    monkeypatch.setenv("MINI_RAG_QDRANT_PATH", str(tmp_path / "qdrant"))

    index = build_vector_store(VectorStoreConfig(store="qdrant"))

    assert isinstance(index, QdrantIndex)
    index.close()


def test_rejects_an_unknown_store():
    with pytest.raises(ValueError, match="numpy"):
        build_vector_store(VectorStoreConfig(store="otro"))


def test_postgres_defaults(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.delenv("MINI_RAG_POSTGRES_URL", raising=False)
    monkeypatch.delenv("MINI_RAG_POSTGRES_TABLE", raising=False)

    config = PostgresVectorStoreConfig.from_env()

    assert config.url is None
    assert config.table == "mini_rag_chunks"
    assert config.pool_min_size == 1
    assert config.pool_max_size == 10
    assert config.metric is SimilarityMetric.COSINE
    assert config.hnsw_m == 16
    assert config.hnsw_ef_construction == 64
    assert config.lock_timeout_ms == 5000


def test_postgres_metric_reads_the_environment(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", "cosine")

    assert PostgresVectorStoreConfig.from_env().metric is SimilarityMetric.COSINE


def test_postgres_rejects_an_unsupported_metric(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_EMBEDDING_METRIC", "dot")

    with pytest.raises(ValueError) as error:
        PostgresVectorStoreConfig.from_env()

    message = str(error.value)
    assert "MINI_RAG_EMBEDDING_METRIC" in message
    assert "cosine" in message
    assert "dot" in message


def test_reads_postgres_from_the_environment(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_VECTOR_STORE", "postgres")
    monkeypatch.setenv("MINI_RAG_POSTGRES_URL", "postgresql://user:secret@localhost:5432/db")
    monkeypatch.setenv("MINI_RAG_POSTGRES_TABLE", "chunks")

    store_config = VectorStoreConfig.from_env()
    pg_config = PostgresVectorStoreConfig.from_env()

    assert store_config.store == "postgres"
    assert pg_config.url == "postgresql://user:secret@localhost:5432/db"
    assert pg_config.table == "chunks"
    assert store_config.fingerprint().startswith("postgres:chunks:")
    assert "secret" not in store_config.fingerprint()


def test_reads_postgres_pool_from_the_environment(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_POSTGRES_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("MINI_RAG_POSTGRES_POOL_MAX_SIZE", "5")

    config = PostgresVectorStoreConfig.from_env()

    assert config.pool_min_size == 2
    assert config.pool_max_size == 5


def test_reads_postgres_hnsw_and_lock_timeout_from_the_environment(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_POSTGRES_HNSW_M", "32")
    monkeypatch.setenv("MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION", "128")
    monkeypatch.setenv("MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS", "2500")

    config = PostgresVectorStoreConfig.from_env()

    assert config.hnsw_m == 32
    assert config.hnsw_ef_construction == 128
    assert config.lock_timeout_ms == 2500


def test_postgres_accepts_zero_lock_timeout(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv("MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS", "0")

    assert PostgresVectorStoreConfig.from_env().lock_timeout_ms == 0


def test_postgres_rejects_an_out_of_range_hnsw_m():
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    for value in (2 - 1, 100 + 1):
        with pytest.raises(ValueError, match="MINI_RAG_POSTGRES_HNSW_M"):
            PostgresVectorStoreConfig(hnsw_m=value)


def test_postgres_rejects_an_out_of_range_hnsw_ef_construction():
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    for value in (4 - 1, 1000 + 1):
        with pytest.raises(ValueError, match="MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION"):
            PostgresVectorStoreConfig(hnsw_ef_construction=value)


def test_postgres_rejects_hnsw_ef_construction_below_twice_m():
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    with pytest.raises(ValueError) as error:
        PostgresVectorStoreConfig(hnsw_m=40, hnsw_ef_construction=79)

    message = str(error.value)
    assert "MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION" in message
    assert "2 * MINI_RAG_POSTGRES_HNSW_M" in message


def test_postgres_rejects_a_negative_lock_timeout():
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    with pytest.raises(ValueError, match="MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS"):
        PostgresVectorStoreConfig(lock_timeout_ms=-1)


@pytest.mark.parametrize(
    "name",
    [
        "MINI_RAG_POSTGRES_HNSW_M",
        "MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION",
        "MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS",
    ],
)
def test_postgres_rejects_non_integer_hnsw_and_lock_settings(monkeypatch, name):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    monkeypatch.setenv(name, "dos")

    with pytest.raises(ValueError, match=name):
        PostgresVectorStoreConfig.from_env()


def test_postgres_rejects_an_invalid_pool_size(monkeypatch):
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    with pytest.raises(ValueError):
        PostgresVectorStoreConfig(pool_min_size=0)
    with pytest.raises(ValueError):
        PostgresVectorStoreConfig(pool_min_size=5, pool_max_size=2)
    monkeypatch.setenv("MINI_RAG_POSTGRES_POOL_MIN_SIZE", "dos")
    with pytest.raises(ValueError, match="MINI_RAG_POSTGRES_POOL_MIN_SIZE"):
        PostgresVectorStoreConfig.from_env()


def test_postgres_rejects_an_invalid_table_name():
    pytest.importorskip("psycopg")
    from mini_rag.infrastructure.outbound.index.postgres_index import PostgresVectorStoreConfig

    with pytest.raises(ValueError):
        PostgresVectorStoreConfig(table="mini; drop table")


def test_postgres_build_requires_the_url():
    pytest.importorskip("psycopg")

    with pytest.raises(ValueError, match="MINI_RAG_POSTGRES_URL"):
        build_vector_store(VectorStoreConfig(store="postgres"))
