"""Proveedor Google Gemini mediante su endpoint compatible con OpenAI.

Es un proveedor compatible: no necesita adaptador propio, solo su perfil con el
endpoint base y los modelos por defecto, reutilizando los clientes genéricos.
"""

from __future__ import annotations

from mini_rag.domain.ports import Embedder, LanguageModel
from mini_rag.infrastructure.outbound.providers.config import (
    ChatConfig,
    EmbeddingConfig,
    ProviderProfile,
)
from mini_rag.infrastructure.outbound.providers.openai_compatible import (
    OpenAIChatClient,
    OpenAIEmbeddingClient,
)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

CHAT_PROFILE = ProviderProfile(
    name="gemini",
    base_url=BASE_URL,
    default_model="gemini-3.8-flash",
)

EMBEDDING_PROFILE = ProviderProfile(
    name="gemini",
    base_url=BASE_URL,
    default_model="gemini-embedding-2-preview",
    modalities=("text",),
)


def build_chat(config: ChatConfig) -> LanguageModel:
    return OpenAIChatClient.from_config(config)


def build_embedder(config: EmbeddingConfig) -> Embedder:
    return OpenAIEmbeddingClient.from_config(config)
