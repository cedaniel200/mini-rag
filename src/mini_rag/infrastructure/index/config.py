"""Configuración del vector store (índice vectorial)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_VECTOR_STORE = "numpy"
DEFAULT_NUMPY_INDEX_DIR = "index"
DEFAULT_MANIFEST_DIR = "index"
DEFAULT_QDRANT_COLLECTION = "mini_rag"
DEFAULT_QDRANT_PATH = "qdrant-data"


@dataclass(frozen=True, slots=True)
class NumpyIndexConfig:
    """Carpeta donde se guarda el índice numpy."""

    path: Path

    @classmethod
    def from_env(cls) -> NumpyIndexConfig:
        return cls(path=Path(os.getenv("MINI_RAG_INDEX_DIR", DEFAULT_NUMPY_INDEX_DIR)))


@dataclass(frozen=True, slots=True)
class QdrantIndexConfig:
    """Conexión a Qdrant: servidor (url) o modo local (path)."""

    collection: str = DEFAULT_QDRANT_COLLECTION
    path: Path | None = None
    url: str | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not self.collection.strip():
            raise ValueError("la colección de Qdrant no puede estar vacía")
        if bool(self.url) == bool(self.path):
            raise ValueError("Qdrant necesita una URL o una ruta local, no ambas")

    @classmethod
    def from_env(cls) -> QdrantIndexConfig:
        url = _env("MINI_RAG_QDRANT_URL")
        api_key = _env("MINI_RAG_QDRANT_API_KEY")
        collection = _env("MINI_RAG_QDRANT_COLLECTION") or DEFAULT_QDRANT_COLLECTION
        if url:
            return cls(collection=collection, url=url, api_key=api_key)
        path = Path(_env("MINI_RAG_QDRANT_PATH") or DEFAULT_QDRANT_PATH)
        return cls(collection=collection, path=path)

    def fingerprint(self) -> str:
        location = self.url or str(self.path)
        return f"qdrant:{location}:{self.collection}"


@dataclass(frozen=True, slots=True)
class VectorStoreConfig:
    """Vector store elegido y configuración de cada uno."""

    store: str
    numpy: NumpyIndexConfig
    qdrant: QdrantIndexConfig

    @classmethod
    def from_env(cls) -> VectorStoreConfig:
        store = (_env("MINI_RAG_VECTOR_STORE") or DEFAULT_VECTOR_STORE).lower()
        return cls(
            store=store,
            numpy=NumpyIndexConfig.from_env(),
            qdrant=QdrantIndexConfig.from_env(),
        )

    def fingerprint(self) -> str:
        """Identifica el almacén para invalidar el manifiesto si cambia."""
        if self.store == "numpy":
            return "numpy"
        if self.store == "qdrant":
            return self.qdrant.fingerprint()
        return self.store


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


@dataclass(frozen=True, slots=True)
class ManifestConfig:
    """Carpeta local donde se guarda el manifiesto del índice."""

    directory: Path

    @classmethod
    def from_env(cls) -> ManifestConfig:
        return cls(directory=Path(os.getenv("MINI_RAG_MANIFEST_DIR", DEFAULT_MANIFEST_DIR)))
