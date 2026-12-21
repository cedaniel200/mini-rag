"""Perfiles de proveedores compatibles con la API de OpenAI.

Un perfil es un dato: URL base, modelos por defecto y los campos extra que el
proveedor necesita en el payload. El cliente no conoce a ningún proveedor.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Datos que identifican a un proveedor y sus campos extra."""

    name: str
    base_url: str
    chat_model: str
    embedding_model: str
    chat_extra: Mapping[str, object] = field(default_factory=dict)
    embedding_extra: Mapping[str, object] = field(default_factory=dict)
    legacy_api_key_env: str | None = None


NVIDIA = ProviderProfile(
    name="nvidia",
    base_url="https://integrate.api.nvidia.com/v1",
    chat_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    embedding_model="nvidia/nemotron-3.5-embed-8b",
    chat_extra={"chat_template_kwargs": {"enable_thinking": False}},
    embedding_extra={
        "input_type": "query",
        "modality": "text",
        "encoding_format": "float",
        "truncate": "END",
    },
    legacy_api_key_env="NVIDIA_API_KEY",
)

PROFILES: Mapping[str, ProviderProfile] = {"nvidia": NVIDIA}


def get_profile(name: str) -> ProviderProfile:
    """Devuelve el perfil del proveedor pedido; falla claro si no existe."""
    try:
        return PROFILES[name.strip().lower()]
    except KeyError:
        known = ", ".join(sorted(PROFILES))
        raise ValueError(f"proveedor desconocido: {name!r}. Conocidos: {known}") from None
