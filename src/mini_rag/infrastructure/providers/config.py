"""Configuración del cliente de modelos, leída del entorno.

Las variables son genéricas; lo específico de cada proveedor (URL base,
modelos por defecto, campos extra) vive en su perfil.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mini_rag.infrastructure.providers.profile import ProviderProfile, get_profile

DEFAULT_PROVIDER = "nvidia"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """Valores que necesita el cliente para hablar con el proveedor."""

    provider: ProviderProfile
    api_key: str
    base_url: str
    chat_model: str
    embedding_model: str
    temperature: float
    top_p: float

    @classmethod
    def from_env(cls) -> ClientConfig:
        provider = _provider()
        api_key = _api_key(provider).strip()
        if not api_key:
            raise ValueError(
                "MINI_RAG_API_KEY no está definida. Copia .env.example a .env y completa el valor."
            )
        return cls(
            provider=provider,
            api_key=api_key,
            base_url=_env("MINI_RAG_BASE_URL", provider.base_url).rstrip("/"),
            chat_model=cls.chat_model_from_env(),
            embedding_model=_env("MINI_RAG_EMBEDDING_MODEL", provider.embedding_model),
            temperature=float(_env("MINI_RAG_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            top_p=float(_env("MINI_RAG_TOP_P", str(DEFAULT_TOP_P))),
        )

    @classmethod
    def chat_model_from_env(cls) -> str:
        """Devuelve el modelo de chat configurado, sin exigir la clave."""
        return _env("MINI_RAG_MODEL", _provider().chat_model)


def _provider() -> ProviderProfile:
    return get_profile(_env("MINI_RAG_PROVIDER", DEFAULT_PROVIDER))


def _api_key(provider: ProviderProfile) -> str:
    generic = os.getenv("MINI_RAG_API_KEY", "")
    if generic.strip():
        return generic
    if provider.legacy_api_key_env:
        return os.getenv(provider.legacy_api_key_env, "")
    return ""


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default
