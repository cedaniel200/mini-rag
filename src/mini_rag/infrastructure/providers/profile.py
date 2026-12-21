"""Perfiles de proveedores compatibles con la API de OpenAI.

Un perfil es un dato: URL base, modelo por defecto y los campos extra que el
proveedor necesita en el payload. Hay perfiles de chat y de embeddings porque
la app puede usar un proveedor distinto para cada uno.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Datos de un proveedor para una capacidad (chat o embeddings)."""

    name: str
    base_url: str
    default_model: str
    extra: Mapping[str, object] = field(default_factory=dict)
    legacy_api_key_env: str | None = None


CHAT_PROFILES: Mapping[str, ProviderProfile] = {
    "nvidia": ProviderProfile(
        name="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        extra={"chat_template_kwargs": {"enable_thinking": False}},
        legacy_api_key_env="NVIDIA_API_KEY",
    ),
}

EMBEDDING_PROFILES: Mapping[str, ProviderProfile] = {
    "nvidia": ProviderProfile(
        name="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="nvidia/nemotron-3.5-embed-8b",
        extra={
            "input_type": "query",
            "modality": "text",
            "encoding_format": "float",
            "truncate": "END",
        },
        legacy_api_key_env="NVIDIA_API_KEY",
    ),
}


def get_chat_profile(name: str) -> ProviderProfile:
    """Devuelve el perfil de chat del proveedor; falla claro si no existe."""
    return _lookup(CHAT_PROFILES, name, "chat")


def get_embedding_profile(name: str) -> ProviderProfile:
    """Devuelve el perfil de embeddings del proveedor; falla claro si no existe."""
    return _lookup(EMBEDDING_PROFILES, name, "embeddings")


def _lookup(profiles: Mapping[str, ProviderProfile], name: str, capability: str) -> ProviderProfile:
    try:
        return profiles[name.strip().lower()]
    except KeyError:
        known = ", ".join(sorted(profiles))
        raise ValueError(
            f"proveedor de {capability} desconocido: {name!r}. Conocidos: {known}"
        ) from None
