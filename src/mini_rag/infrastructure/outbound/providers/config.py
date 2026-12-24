"""Configuración de los modelos, leída del entorno.

Las variables son genéricas y van separadas por capacidad: el chat y los
embeddings pueden usar proveedores, claves, URLs y modelos distintos. Lo
específico de cada proveedor vive en su perfil.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from mini_rag.domain.models import DEFAULT_SIMILARITY_METRIC, SimilarityMetric
from mini_rag.infrastructure.outbound.providers.registry import (
    get_chat_profile,
    get_embedding_profile,
)

DEFAULT_PROVIDER = "nvidia"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_PROVIDER_TIMEOUT = 60.0
DEFAULT_PROVIDER_MAX_RETRIES = 2
DEFAULT_PROVIDER_BACKOFF = 0.5
DEFAULT_EMBEDDING_BATCH_SIZE = 64
SHARED_API_KEY_ENV = "MINI_RAG_API_KEY"


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Datos de un proveedor para una capacidad (chat o embeddings)."""

    name: str
    base_url: str
    default_model: str
    extra: Mapping[str, object] = field(default_factory=dict)
    modalities: tuple[str, ...] = ("text",)


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """Timeout, reintentos y backoff de las llamadas a proveedores."""

    timeout: float = DEFAULT_PROVIDER_TIMEOUT
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES
    backoff: float = DEFAULT_PROVIDER_BACKOFF

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("MINI_RAG_PROVIDER_TIMEOUT debe ser un número mayor que 0")
        if self.max_retries < 0:
            raise ValueError("MINI_RAG_PROVIDER_MAX_RETRIES debe ser 0 o mayor")
        if not math.isfinite(self.backoff) or self.backoff < 0:
            raise ValueError("MINI_RAG_PROVIDER_BACKOFF debe ser 0 o mayor")

    @classmethod
    def from_env(cls) -> RetryConfig:
        """Lee timeout, reintentos y backoff del entorno, con defaults."""
        return cls(
            timeout=_env_float("MINI_RAG_PROVIDER_TIMEOUT", DEFAULT_PROVIDER_TIMEOUT),
            max_retries=_env_int("MINI_RAG_PROVIDER_MAX_RETRIES", DEFAULT_PROVIDER_MAX_RETRIES),
            backoff=_env_float("MINI_RAG_PROVIDER_BACKOFF", DEFAULT_PROVIDER_BACKOFF),
        )


@dataclass(frozen=True, slots=True)
class ChatConfig:
    """Lo que necesita el cliente de chat."""

    provider: ProviderProfile
    api_key: str
    base_url: str
    model: str
    temperature: float
    top_p: float
    retry: RetryConfig = field(default_factory=RetryConfig)

    @classmethod
    def from_env(cls) -> ChatConfig:
        provider = get_chat_profile(_env("MINI_RAG_CHAT_PROVIDER", DEFAULT_PROVIDER))
        api_key = _api_key("MINI_RAG_CHAT_API_KEY")
        if not api_key:
            raise ValueError(
                "MINI_RAG_CHAT_API_KEY no está definida. "
                "Copia .env.example a .env y completa el valor."
            )
        return cls(
            provider=provider,
            api_key=api_key,
            base_url=_env("MINI_RAG_CHAT_BASE_URL", provider.base_url).rstrip("/"),
            model=cls.model_from_env(),
            temperature=float(_env("MINI_RAG_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            top_p=float(_env("MINI_RAG_TOP_P", str(DEFAULT_TOP_P))),
            retry=RetryConfig.from_env(),
        )

    @classmethod
    def model_from_env(cls) -> str:
        """Devuelve el modelo de chat configurado, sin exigir la clave."""
        provider = get_chat_profile(_env("MINI_RAG_CHAT_PROVIDER", DEFAULT_PROVIDER))
        return _env("MINI_RAG_CHAT_MODEL", provider.default_model)


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Lo que necesita el cliente de embeddings."""

    provider: ProviderProfile
    api_key: str
    base_url: str
    model: str
    retry: RetryConfig = field(default_factory=RetryConfig)
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    metric: SimilarityMetric = DEFAULT_SIMILARITY_METRIC

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("MINI_RAG_EMBEDDING_BATCH_SIZE debe ser un entero mayor o igual a 1")

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        provider = get_embedding_profile(_env("MINI_RAG_EMBEDDING_PROVIDER", DEFAULT_PROVIDER))
        metric = _embedding_metric_from_env()
        api_key = _api_key("MINI_RAG_EMBEDDING_API_KEY")
        if not api_key:
            raise ValueError(
                "MINI_RAG_EMBEDDING_API_KEY no está definida. "
                "Copia .env.example a .env y completa el valor."
            )
        return cls(
            provider=provider,
            api_key=api_key,
            base_url=_env("MINI_RAG_EMBEDDING_BASE_URL", provider.base_url).rstrip("/"),
            model=_env("MINI_RAG_EMBEDDING_MODEL", provider.default_model),
            retry=RetryConfig.from_env(),
            batch_size=_env_int("MINI_RAG_EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE),
            metric=metric,
        )


def _embedding_metric_from_env() -> SimilarityMetric:
    raw = os.getenv("MINI_RAG_EMBEDDING_METRIC")
    if raw is None or not raw.strip():
        return DEFAULT_SIMILARITY_METRIC
    try:
        return SimilarityMetric.parse(raw)
    except ValueError as error:
        raise ValueError(f"MINI_RAG_EMBEDDING_METRIC no es válida: {error}") from None


def _api_key(specific_env: str) -> str:
    """Clave de la capacidad: la suya o, si no está, la compartida."""
    same_or_shared = (specific_env, SHARED_API_KEY_ENV)
    for name in same_or_shared:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} debe ser un número válido; recibido {raw!r}") from None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} debe ser un entero válido; recibido {raw!r}") from None
