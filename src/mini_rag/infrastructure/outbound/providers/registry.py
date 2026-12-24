"""Registro de proveedores de modelos: nombre -> módulo, con import diferido.

Cada módulo de proveedor expone ``CHAT_PROFILE`` y/o ``EMBEDDING_PROFILE`` y
``build_chat(config)`` / ``build_embedder(config)`` para las capacidades que
ofrece. Añadir un proveedor es crear su módulo y añadir su entrada a
``_MODULES``; quitarlo es borrar su módulo y su entrada.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from mini_rag.domain.ports import Embedder, LanguageModel

if TYPE_CHECKING:
    from mini_rag.infrastructure.outbound.providers.config import (
        ChatConfig,
        EmbeddingConfig,
        ProviderProfile,
    )

_MODULES: dict[str, str] = {
    "anthropic": "mini_rag.infrastructure.outbound.providers.anthropic",
    "gemini": "mini_rag.infrastructure.outbound.providers.gemini",
    "nvidia": "mini_rag.infrastructure.outbound.providers.nvidia",
}


def provider_names() -> tuple[str, ...]:
    """Nombres de los proveedores registrados."""
    return tuple(sorted(_MODULES))


def get_chat_profile(name: str) -> ProviderProfile:
    """Devuelve el perfil de chat del proveedor; falla claro si no existe."""
    return _profile(name, "chat", "CHAT_PROFILE")


def get_embedding_profile(name: str) -> ProviderProfile:
    """Devuelve el perfil de embeddings del proveedor; falla claro si no existe."""
    return _profile(name, "embeddings", "EMBEDDING_PROFILE")


def build_chat(config: ChatConfig) -> LanguageModel:
    """Construye el modelo de chat del proveedor configurado."""
    module = _load(config.provider.name, "chat")
    builder = getattr(module, "build_chat", None)
    if builder is None:
        raise ValueError(f"el proveedor {config.provider.name!r} no ofrece chat")
    return builder(config)


def build_embedder(config: EmbeddingConfig) -> Embedder:
    """Construye el embeddings del proveedor configurado."""
    module = _load(config.provider.name, "embeddings")
    builder = getattr(module, "build_embedder", None)
    if builder is None:
        raise ValueError(f"el proveedor {config.provider.name!r} no ofrece embeddings")
    return builder(config)


def _profile(name: str, capability: str, attribute: str) -> ProviderProfile:
    module = _load(name, capability)
    profile = getattr(module, attribute, None)
    if profile is None:
        raise ValueError(f"el proveedor {name!r} no ofrece {capability}")
    return profile


def _load(name: str, capability: str) -> ModuleType:
    key = name.strip().lower()
    try:
        module_name = _MODULES[key]
    except KeyError:
        known = ", ".join(sorted(_MODULES))
        raise ValueError(
            f"proveedor de {capability} desconocido: {name!r}. Conocidos: {known}"
        ) from None
    try:
        return import_module(module_name)
    except ImportError as error:
        raise ValueError(str(error)) from error
