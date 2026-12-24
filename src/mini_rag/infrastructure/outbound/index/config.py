"""Configuración del vector store (índice vectorial) y del manifiesto."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_VECTOR_STORE = "numpy"
DEFAULT_MANIFEST_DIR = "index"


@dataclass(frozen=True, slots=True)
class VectorStoreConfig:
    """Vector store elegido; cada implementación lee su propia configuración."""

    store: str = DEFAULT_VECTOR_STORE

    @classmethod
    def from_env(cls) -> VectorStoreConfig:
        store = (_env("MINI_RAG_VECTOR_STORE") or DEFAULT_VECTOR_STORE).lower()
        return cls(store=store)

    def fingerprint(self) -> str:
        """Identifica el almacén para invalidar el manifiesto si cambia."""
        from mini_rag.infrastructure.outbound.index.registry import store_fingerprint

        return store_fingerprint(self.store)


@dataclass(frozen=True, slots=True)
class ManifestConfig:
    """Carpeta local donde se guarda el manifiesto del índice."""

    directory: Path

    @classmethod
    def from_env(cls) -> ManifestConfig:
        return cls(directory=Path(os.getenv("MINI_RAG_MANIFEST_DIR", DEFAULT_MANIFEST_DIR)))


def _env(name: str) -> str:
    return os.getenv(name, "").strip()
