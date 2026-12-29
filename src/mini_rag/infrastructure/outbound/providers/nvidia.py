"""Proveedor NVIDIA: perfiles y adaptadores compatibles con OpenAI."""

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

CHAT_PROFILE = ProviderProfile(
    name="nvidia",
    base_url="https://integrate.api.nvidia.com/v1",
    default_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    extra={"chat_template_kwargs": {"enable_thinking": False}},
)

EMBEDDING_PROFILE = ProviderProfile(
    name="nvidia",
    base_url="https://integrate.api.nvidia.com/v1",
    default_model="nvidia/nemotron-3.5-embed-8b",
    modalities=("text",),
    extra={
        "input_type": "query",
        "modality": "text",
        "encoding_format": "float",
        "truncate": "END",
    },
)


def build_chat(config: ChatConfig) -> LanguageModel:
    return OpenAIChatClient.from_config(config)


def build_embedder(config: EmbeddingConfig) -> Embedder:
    return OpenAIEmbeddingClient.from_config(config)
