"""Caché persistente de embeddings de documentos.

Evita volver a vectorizar fragmentos sin cambios entre ingestas. La clave de
cada vector combina la identidad del espacio de embeddings y el contenido de la
entrada. Es un decorador sobre ``Embedder`` con fallo abierto: si la caché falla,
se usa el embedder real y la ingesta continúa.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from mini_rag.domain.models import (
    ContentPart,
    EmbeddingIdentity,
    EmbeddingInput,
)
from mini_rag.domain.ports import Embedder, EmbeddingCache

DEFAULT_CACHE_FILE = "embedding-cache.sqlite3"
_DISABLED_VALUES = frozenset({"off", "none", "false", "0"})
_SQLITE_PARAM_CHUNK = 500
_CREATE_TABLE = (
    "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
)
_LOGGER = logging.getLogger("mini_rag.cache")


@dataclass(frozen=True, slots=True)
class EmbeddingCacheConfig:
    """Ruta de la caché de embeddings, o ``None`` si está desactivada."""

    path: Path | None

    def __post_init__(self) -> None:
        if self.path is not None:
            _validate_cache_path(self.path)

    @classmethod
    def from_env(cls, default_dir: Path) -> EmbeddingCacheConfig:
        """Lee ``MINI_RAG_EMBEDDING_CACHE``; vacío usa el archivo por defecto."""
        raw = os.getenv("MINI_RAG_EMBEDDING_CACHE", "")
        value = raw.strip()
        if not value:
            return cls(default_dir / DEFAULT_CACHE_FILE)
        if value.lower() in _DISABLED_VALUES:
            return cls(None)
        return cls(Path(value))


class SqliteEmbeddingCache:
    """``EmbeddingCache`` respaldada por un archivo SQLite local."""

    def __init__(self, path: Path) -> None:
        _validate_cache_path(path)
        self._path = path

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Sequence[float]]:
        if not keys or not self._path.exists():
            return {}
        unique_keys = list(dict.fromkeys(keys))
        result: dict[str, list[float]] = {}
        with closing(sqlite3.connect(self._path)) as connection:
            with connection:
                connection.execute(_CREATE_TABLE)
            for chunk in _chunks(unique_keys):
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT cache_key, vector FROM embeddings WHERE cache_key IN ({placeholders})",
                    chunk,
                )
                for key, raw in rows:
                    vector = _parse_vector(raw)
                    if vector is not None:
                        result[key] = vector
        return result

    def put_many(self, entries: Mapping[str, Sequence[float]]) -> None:
        if not entries:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            (str(key), json.dumps([float(value) for value in vector]))
            for key, vector in entries.items()
        ]
        with closing(sqlite3.connect(self._path)) as connection:
            with connection:
                connection.execute(_CREATE_TABLE)
                connection.executemany(
                    "INSERT OR REPLACE INTO embeddings (cache_key, vector) VALUES (?, ?)",
                    rows,
                )


class CachedEmbedder:
    """Decorador de ``Embedder`` que sirve de la caché los documentos ya vistos."""

    def __init__(
        self,
        embedder: Embedder,
        cache: EmbeddingCache,
        identity: EmbeddingIdentity,
    ) -> None:
        self._embedder = embedder
        self._cache = cache
        self._identity = identity

    def embed_documents(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        if not inputs:
            return []
        keys = [embedding_cache_key(item, self._identity) for item in inputs]
        cached = self._read(keys)
        missing: dict[str, EmbeddingInput] = {}
        for key, item in zip(keys, inputs, strict=True):
            if key not in cached:
                missing.setdefault(key, item)
        if missing:
            missing_keys = list(missing)
            missing_inputs = [missing[key] for key in missing_keys]
            vectors = self._embedder.embed_documents(missing_inputs)
            if len(vectors) != len(missing_inputs):
                raise ValueError(
                    "el embedder devolvió "
                    f"{len(vectors)} vectores para {len(missing_inputs)} entradas"
                )
            embedded = [[float(value) for value in vector] for vector in vectors]
            self._write(dict(zip(missing_keys, embedded, strict=True)))
            for key, vector in zip(missing_keys, embedded, strict=True):
                cached[key] = list(vector)
        return [list(cached[key]) for key in keys]

    def embed_query(self, input: EmbeddingInput) -> list[float]:
        """Las consultas no se cachean: siempre las vectoriza el embedder real."""
        return self._embedder.embed_query(input)

    def _read(self, keys: Sequence[str]) -> dict[str, Sequence[float]]:
        try:
            return dict(self._cache.get_many(keys))
        except Exception as error:
            _LOGGER.warning("no se pudo leer la caché de embeddings: %s", error)
            return {}

    def _write(self, entries: Mapping[str, Sequence[float]]) -> None:
        if not entries:
            return
        try:
            self._cache.put_many(entries)
        except Exception as error:
            _LOGGER.warning("no se pudo guardar la caché de embeddings: %s", error)


def embedding_cache_key(input: EmbeddingInput, identity: EmbeddingIdentity) -> str:
    """Clave determinista de un vector: identidad de embeddings y contenido."""
    payload = {
        "identity": {
            "provider": identity.provider,
            "model": identity.model,
            "modalities": list(identity.modalities),
            "input_schema": identity.input_schema,
            "metric": identity.metric.value,
        },
        "parts": [_part_payload(part) for part in input.parts],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _part_payload(part: ContentPart) -> dict[str, object]:
    if part.text is not None:
        return {"text": part.text}
    assert part.media is not None
    return {
        "media": {
            "kind": part.media.kind,
            "mime_type": part.media.mime_type,
            "digest": part.media.digest,
            "name": part.media.name,
        }
    }


def _validate_cache_path(path: Path) -> None:
    if not str(path).strip() or str(path) == ".":
        raise ValueError("la ruta de la caché de embeddings no puede estar vacía")


def _parse_vector(raw: object) -> list[float] | None:
    if not isinstance(raw, str):
        return None
    try:
        decoded = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(decoded, list):
        return None
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in decoded
    ):
        return None
    return [float(value) for value in decoded]


def _chunks(keys: Sequence[str]) -> list[list[str]]:
    return [
        list(keys[start : start + _SQLITE_PARAM_CHUNK])
        for start in range(0, len(keys), _SQLITE_PARAM_CHUNK)
    ]
