"""Registro de vector stores: nombre -> módulo, con import diferido.

Cada módulo de store expone ``config_from_env()`` y ``create_index(config)``.
Añadir un store es crear su módulo y añadir su entrada a ``_MODULES``; quitarlo
es borrar su módulo y su entrada.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from mini_rag.domain.ports import ChunkIndex

_MODULES: dict[str, str] = {
    "numpy": "mini_rag.infrastructure.outbound.index.numpy_index",
    "qdrant": "mini_rag.infrastructure.outbound.index.qdrant_index",
    "postgres": "mini_rag.infrastructure.outbound.index.postgres_index",
}


def store_names() -> tuple[str, ...]:
    """Nombres de los vector stores registrados."""
    return tuple(_MODULES)


def store_fingerprint(store: str) -> str:
    """Huella de la configuración actual del store, sin abrir conexiones."""
    module = _load(store)
    return module.config_from_env().fingerprint()


def build_store(store: str) -> ChunkIndex:
    """Construye el store registrado a partir de su configuración del entorno."""
    module = _load(store)
    return module.create_index(module.config_from_env())


def _load(store: str) -> ModuleType:
    try:
        module_name = _MODULES[store]
    except KeyError:
        known = ", ".join(sorted(_MODULES))
        raise ValueError(f"vector store desconocido: {store!r}. Conocidos: {known}") from None
    try:
        return import_module(module_name)
    except ImportError as error:
        raise ValueError(str(error)) from error
