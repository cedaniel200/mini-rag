"""Pruebas de la caché persistente de embeddings y su integración en la ingesta."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from enum import StrEnum
from pathlib import Path

import pytest

from mini_rag.application.ingest_document import IngestDocument
from mini_rag.domain.models import (
    Block,
    ContentPart,
    EmbeddingIdentity,
    EmbeddingInput,
    MediaRef,
)
from mini_rag.infrastructure.outbound.cache.embeddings import (
    DEFAULT_CACHE_FILE,
    CachedEmbedder,
    EmbeddingCacheConfig,
    SqliteEmbeddingCache,
    embedding_cache_key,
)
from mini_rag.infrastructure.outbound.document.chunkers import BlocksChunker

IDENTITY = EmbeddingIdentity(provider="nvidia", model="nvidia/embed")


@pytest.fixture(autouse=True)
def _enable_cache_logger():
    logger = logging.getLogger("mini_rag.cache")
    previous = logger.disabled
    logger.disabled = False
    yield
    logger.disabled = previous


def _vector(text: str) -> list[float]:
    return [float(len(text)), float(sum(ord(char) for char in text) % 1000)]


class FakeEmbedder:
    def __init__(self, *, fail: bool = False, mismatch: bool = False) -> None:
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self._fail = fail
        self._mismatch = mismatch

    def embed_documents(self, inputs):
        self.document_calls.append([item.text for item in inputs])
        if self._fail:
            raise RuntimeError("proveedor caído")
        if self._mismatch:
            return []
        return [_vector(item.text) for item in inputs]

    def embed_query(self, input):
        self.query_calls.append(input.text)
        return [9.0, 9.0]


class RecordingCache:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})
        self.get_calls: list[list[str]] = []
        self.put_calls: list[dict[str, list[float]]] = []

    def get_many(self, keys):
        self.get_calls.append(list(keys))
        return {key: self.values[key] for key in keys if key in self.values}

    def put_many(self, entries):
        copied = {key: list(vector) for key, vector in entries.items()}
        self.put_calls.append(copied)
        self.values.update(copied)


class FailingCache:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_many(self, keys):
        self.calls.append("get")
        raise sqlite3.OperationalError("disco lleno")

    def put_many(self, entries):
        self.calls.append("put")
        raise OSError("no se puede escribir")


class FakeSource:
    def __init__(self, blocks, digest="hash-1", name="doc.md") -> None:
        self._blocks = blocks
        self._digest = digest
        self._name = name

    def name(self):
        return self._name

    def digest(self):
        return self._digest

    def extract(self):
        return self._blocks


class FakeIndex:
    def __init__(self) -> None:
        self.replaced = []

    def replace(self, chunks, vectors):
        self.replaced.append((list(chunks), list(vectors)))

    def search(self, vector, limit):
        return []

    def ping(self):
        return

    def close(self):
        return


class ForcedManifest:
    """Simula un manifiesto ausente para forzar la ingesta dos veces."""

    def load(self):
        return None

    def save(self, record):
        return


def _text_input(text: str) -> EmbeddingInput:
    return EmbeddingInput.from_text(text)


def _media_input(**overrides) -> EmbeddingInput:
    data = {
        "kind": "image",
        "mime_type": "image/png",
        "digest": "abc123",
        "name": "foto.png",
        **overrides,
    }
    return EmbeddingInput(parts=(ContentPart.from_media(MediaRef(**data)),))


class _OtherMetric(StrEnum):
    DOT = "dot"


# --- Configuración ---


def test_config_defaults_inside_default_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("MINI_RAG_EMBEDDING_CACHE", raising=False)
    default_dir = tmp_path / "missing" / "index"

    config = EmbeddingCacheConfig.from_env(default_dir)

    assert config.path == default_dir / DEFAULT_CACHE_FILE
    assert config.path == default_dir / "embedding-cache.sqlite3"
    assert not default_dir.exists()


def test_config_empty_env_uses_default(monkeypatch, tmp_path):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_CACHE", "   ")

    config = EmbeddingCacheConfig.from_env(tmp_path)

    assert config.path == tmp_path / DEFAULT_CACHE_FILE


def test_config_custom_path(monkeypatch, tmp_path):
    custom = tmp_path / "custom" / "vectors.sqlite3"
    monkeypatch.setenv("MINI_RAG_EMBEDDING_CACHE", str(custom))

    config = EmbeddingCacheConfig.from_env(tmp_path)

    assert config.path == custom
    assert not custom.parent.exists()


@pytest.mark.parametrize("value", ["off", "OFF", "none", "False", "0"])
def test_config_disabled_values(monkeypatch, tmp_path, value):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_CACHE", value)

    config = EmbeddingCacheConfig.from_env(tmp_path)

    assert config.path is None


@pytest.mark.parametrize("path", [Path("   "), Path("")])
def test_config_rejects_blank_path(path):
    with pytest.raises(ValueError, match="vacía"):
        EmbeddingCacheConfig(path=path)


# --- SqliteEmbeddingCache ---


def test_sqlite_round_trip_and_missing_keys(tmp_path):
    cache = SqliteEmbeddingCache(tmp_path / "cache.sqlite3")

    cache.put_many({"a": [1.0, 2.0], "b": [3.5]})

    assert cache.get_many(["a", "b", "missing"]) == {"a": [1.0, 2.0], "b": [3.5]}


def test_sqlite_persists_between_instances(tmp_path):
    path = tmp_path / "cache.sqlite3"
    SqliteEmbeddingCache(path).put_many({"a": [1.0, 2.0]})

    assert SqliteEmbeddingCache(path).get_many(["a"]) == {"a": [1.0, 2.0]}


def test_sqlite_get_many_on_missing_file_returns_empty(tmp_path):
    path = tmp_path / "missing" / "cache.sqlite3"
    cache = SqliteEmbeddingCache(path)

    assert cache.get_many(["a"]) == {}
    assert not path.exists()


def test_sqlite_handles_more_than_500_keys(tmp_path):
    cache = SqliteEmbeddingCache(tmp_path / "cache.sqlite3")
    entries = {f"key-{index}": [float(index), 0.5] for index in range(1200)}

    cache.put_many(entries)
    loaded = cache.get_many(list(entries))

    assert len(loaded) == 1200
    assert loaded == entries


def test_sqlite_overwrites_existing_key(tmp_path):
    cache = SqliteEmbeddingCache(tmp_path / "cache.sqlite3")
    cache.put_many({"a": [1.0]})

    cache.put_many({"a": [2.0, 3.0]})

    assert cache.get_many(["a"]) == {"a": [2.0, 3.0]}


def test_sqlite_ignores_corrupt_rows(tmp_path):
    path = tmp_path / "cache.sqlite3"
    cache = SqliteEmbeddingCache(path)
    cache.put_many({"good": [1.0, 2.0]})
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                "INSERT INTO embeddings (cache_key, vector) VALUES (?, ?)",
                ("broken-json", "{not-json"),
            )
            connection.execute(
                "INSERT INTO embeddings (cache_key, vector) VALUES (?, ?)",
                ("wrong-type", json.dumps({"value": 1})),
            )

    assert cache.get_many(["good", "broken-json", "wrong-type"]) == {"good": [1.0, 2.0]}


def test_sqlite_creates_parent_directory_on_write(tmp_path):
    path = tmp_path / "nested" / "dir" / "cache.sqlite3"
    cache = SqliteEmbeddingCache(path)

    cache.put_many({"a": [1.0]})

    assert path.exists()
    assert cache.get_many(["a"]) == {"a": [1.0]}


# --- Clave de caché ---


def test_cache_key_is_stable_for_same_input_and_identity():
    first = embedding_cache_key(_text_input("hola"), IDENTITY)
    second = embedding_cache_key(_text_input("hola"), IDENTITY)

    assert first == second


def test_cache_key_changes_with_text_and_media():
    base = embedding_cache_key(_text_input("hola"), IDENTITY)
    other_text = embedding_cache_key(_text_input("adiós"), IDENTITY)
    media = embedding_cache_key(_media_input(), IDENTITY)
    other_media = embedding_cache_key(_media_input(digest="otro"), IDENTITY)

    assert base != other_text
    assert media != other_media
    assert base != media


def test_cache_key_changes_with_embedding_identity():
    text = _text_input("hola")
    base = embedding_cache_key(text, IDENTITY)
    variations = [
        EmbeddingIdentity(provider="gemini", model=IDENTITY.model),
        EmbeddingIdentity(provider=IDENTITY.provider, model="otro/modelo"),
        EmbeddingIdentity(
            provider=IDENTITY.provider,
            model=IDENTITY.model,
            modalities=("text", "image"),
        ),
        EmbeddingIdentity(
            provider=IDENTITY.provider,
            model=IDENTITY.model,
            input_schema="parts-v2",
        ),
        EmbeddingIdentity(
            provider=IDENTITY.provider,
            model=IDENTITY.model,
            metric=_OtherMetric.DOT,
        ),
    ]

    keys = [embedding_cache_key(text, identity) for identity in variations]

    assert base not in keys
    assert len(set(keys)) == len(keys)


# --- CachedEmbedder ---


def test_cached_embedder_embeds_once_and_reuses(tmp_path):
    path = tmp_path / "cache.sqlite3"
    embedder = FakeEmbedder()
    cached = CachedEmbedder(embedder, SqliteEmbeddingCache(path), identity=IDENTITY)
    inputs = [_text_input("uno"), _text_input("dos")]

    first = cached.embed_documents(inputs)
    second = cached.embed_documents(inputs)

    assert first == [_vector("uno"), _vector("dos")]
    assert second == first
    assert embedder.document_calls == [["uno", "dos"]]

    fresh_embedder = FakeEmbedder()
    fresh_cached = CachedEmbedder(fresh_embedder, SqliteEmbeddingCache(path), identity=IDENTITY)
    assert fresh_cached.embed_documents(inputs) == first
    assert fresh_embedder.document_calls == []


def test_cached_embedder_only_embeds_new_inputs(tmp_path):
    embedder = FakeEmbedder()
    cached = CachedEmbedder(
        embedder, SqliteEmbeddingCache(tmp_path / "cache.sqlite3"), identity=IDENTITY
    )

    cached.embed_documents([_text_input("uno"), _text_input("dos")])
    cached.embed_documents([_text_input("uno"), _text_input("tres")])

    assert embedder.document_calls == [["uno", "dos"], ["tres"]]


def test_cached_embedder_deduplicates_inputs_within_batch():
    embedder = FakeEmbedder()
    cached = CachedEmbedder(embedder, RecordingCache(), identity=IDENTITY)

    vectors = cached.embed_documents([_text_input("uno"), _text_input("dos"), _text_input("uno")])

    assert embedder.document_calls == [["uno", "dos"]]
    assert vectors == [_vector("uno"), _vector("dos"), _vector("uno")]


def test_cached_embedder_preserves_output_order_with_mixed_cache_hits():
    embedder = FakeEmbedder()
    cached = CachedEmbedder(embedder, RecordingCache(), identity=IDENTITY)
    cached.embed_documents([_text_input("dos")])

    vectors = cached.embed_documents([_text_input("uno"), _text_input("dos"), _text_input("tres")])

    assert embedder.document_calls == [["dos"], ["uno", "tres"]]
    assert vectors == [_vector("uno"), _vector("dos"), _vector("tres")]


def test_cached_embedder_embed_query_always_delegates_without_cache():
    embedder = FakeEmbedder()
    cache = RecordingCache()
    cached = CachedEmbedder(embedder, cache, identity=IDENTITY)

    vector = cached.embed_query(_text_input("pregunta"))

    assert vector == [9.0, 9.0]
    assert embedder.query_calls == ["pregunta"]
    assert cache.get_calls == []
    assert cache.put_calls == []


def test_cached_embedder_falls_back_when_cache_fails(caplog):
    embedder = FakeEmbedder()
    cache = FailingCache()
    cached = CachedEmbedder(embedder, cache, identity=IDENTITY)

    with caplog.at_level(logging.WARNING, logger="mini_rag.cache"):
        vectors = cached.embed_documents([_text_input("uno")])

    assert vectors == [_vector("uno")]
    assert cache.calls == ["get", "put"]
    warnings = [record for record in caplog.records if record.name == "mini_rag.cache"]
    assert len(warnings) == 2
    assert all(record.levelno == logging.WARNING for record in warnings)


def test_cached_embedder_does_not_store_when_embedder_fails():
    cache = RecordingCache()
    cached = CachedEmbedder(FakeEmbedder(fail=True), cache, identity=IDENTITY)

    with pytest.raises(RuntimeError, match="proveedor"):
        cached.embed_documents([_text_input("uno")])

    assert cache.put_calls == []


def test_cached_embedder_does_not_store_when_vector_count_mismatches():
    cache = RecordingCache()
    cached = CachedEmbedder(FakeEmbedder(mismatch=True), cache, identity=IDENTITY)

    with pytest.raises(ValueError, match="vectores"):
        cached.embed_documents([_text_input("uno")])

    assert cache.put_calls == []


def test_cached_embedder_empty_batch_does_not_call_embedder_or_cache():
    embedder = FakeEmbedder()
    cache = RecordingCache()
    cached = CachedEmbedder(embedder, cache, identity=IDENTITY)

    assert cached.embed_documents([]) == []
    assert embedder.document_calls == []
    assert cache.get_calls == []


# --- Integración ligera con IngestDocument ---


def _block(text: str, section: str) -> Block:
    return Block.from_text(section=section, text=text)


def test_two_ingestions_reuse_cached_embeddings(tmp_path):
    embedder = FakeEmbedder()
    cached = CachedEmbedder(
        embedder, SqliteEmbeddingCache(tmp_path / "cache.sqlite3"), identity=IDENTITY
    )
    index = FakeIndex()
    source = FakeSource([_block("alpha", "A"), _block("beta", "B")])
    app = IngestDocument(
        [source],
        BlocksChunker(),
        cached,
        index,
        ForcedManifest(),
        IDENTITY,
    )

    assert app() == 2
    assert app() == 2

    assert embedder.document_calls == [["alpha", "beta"]]
    assert len(index.replaced) == 2


def test_second_ingestion_with_changed_document_only_embeds_new_chunks(tmp_path):
    embedder = FakeEmbedder()
    cached = CachedEmbedder(
        embedder, SqliteEmbeddingCache(tmp_path / "cache.sqlite3"), identity=IDENTITY
    )
    first = IngestDocument(
        [FakeSource([_block("alpha", "A"), _block("beta", "B")], digest="hash-1")],
        BlocksChunker(),
        cached,
        FakeIndex(),
        ForcedManifest(),
        IDENTITY,
    )
    second = IngestDocument(
        [FakeSource([_block("alpha", "A"), _block("gamma", "C")], digest="hash-2")],
        BlocksChunker(),
        cached,
        FakeIndex(),
        ForcedManifest(),
        IDENTITY,
    )

    assert first() == 2
    assert second() == 2

    assert embedder.document_calls == [["alpha", "beta"], ["gamma"]]
