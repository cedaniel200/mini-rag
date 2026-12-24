import pytest

from mini_rag.infrastructure.outbound.providers.config import ChatConfig, EmbeddingConfig
from mini_rag.infrastructure.outbound.providers.registry import (
    build_chat,
    get_chat_profile,
    get_embedding_profile,
    provider_names,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "MINI_RAG_CHAT_PROVIDER",
        "MINI_RAG_CHAT_API_KEY",
        "MINI_RAG_CHAT_BASE_URL",
        "MINI_RAG_CHAT_MODEL",
        "MINI_RAG_TEMPERATURE",
        "MINI_RAG_TOP_P",
        "MINI_RAG_EMBEDDING_PROVIDER",
        "MINI_RAG_EMBEDDING_API_KEY",
        "MINI_RAG_EMBEDDING_BASE_URL",
        "MINI_RAG_EMBEDDING_MODEL",
        "MINI_RAG_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


# --- Chat ---------------------------------------------------------------


def test_chat_defaults_come_from_the_profile(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "clave")

    config = ChatConfig.from_env()

    assert config.provider.name == "nvidia"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert config.temperature == 1.0
    assert config.top_p == 0.95


def test_chat_prefers_its_key_over_the_shared_one(monkeypatch):
    monkeypatch.setenv("MINI_RAG_API_KEY", "compartida")
    assert ChatConfig.from_env().api_key == "compartida"

    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "propia")
    assert ChatConfig.from_env().api_key == "propia"


def test_chat_rejects_a_missing_api_key():
    with pytest.raises(ValueError):
        ChatConfig.from_env()


def test_chat_overrides_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "clave")
    monkeypatch.setenv("MINI_RAG_CHAT_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("MINI_RAG_CHAT_MODEL", "otro/chat")
    monkeypatch.setenv("MINI_RAG_TEMPERATURE", "0.2")
    monkeypatch.setenv("MINI_RAG_TOP_P", "0.8")

    config = ChatConfig.from_env()

    assert config.base_url == "http://localhost:11434/v1"
    assert config.model == "otro/chat"
    assert config.temperature == 0.2
    assert config.top_p == 0.8


def test_chat_rejects_an_unknown_provider(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHAT_PROVIDER", "otro")

    with pytest.raises(ValueError) as error:
        ChatConfig.from_env()

    assert "nvidia" in str(error.value)


# --- Embeddings ---------------------------------------------------------


def test_embedding_defaults_come_from_the_profile(monkeypatch):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_API_KEY", "clave")

    config = EmbeddingConfig.from_env()

    assert config.provider.name == "nvidia"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.model == "nvidia/nemotron-3.5-embed-8b"


def test_embedding_uses_the_shared_key_when_its_own_is_missing(monkeypatch):
    monkeypatch.setenv("MINI_RAG_API_KEY", "compartida")

    assert EmbeddingConfig.from_env().api_key == "compartida"


def test_embedding_prefers_its_own_key_over_the_shared_one(monkeypatch):
    monkeypatch.setenv("MINI_RAG_API_KEY", "compartida")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_API_KEY", "propia")

    assert EmbeddingConfig.from_env().api_key == "propia"


def test_embedding_overrides_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_API_KEY", "clave")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_MODEL", "otro/embed")

    config = EmbeddingConfig.from_env()

    assert config.base_url == "http://localhost:11434/v1"
    assert config.model == "otro/embed"


def test_chat_and_embeddings_are_configured_independently(monkeypatch):
    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "clave-chat")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_PROVIDER", "otro")

    assert ChatConfig.from_env().api_key == "clave-chat"
    with pytest.raises(ValueError) as error:
        EmbeddingConfig.from_env()
    assert "embeddings" in str(error.value)


# --- Perfiles -----------------------------------------------------------


def test_profiles_are_looked_up_case_insensitive():
    chat = get_chat_profile(" NVIDIA ")
    embeddings = get_embedding_profile("NVIDIA")

    assert chat.extra == {"chat_template_kwargs": {"enable_thinking": False}}
    assert embeddings.extra["input_type"] == "query"
    assert embeddings.modalities == ("text",)


def test_registry_lists_the_providers():
    assert provider_names() == ("anthropic", "gemini", "nvidia")


def test_anthropic_chat_profile():
    profile = get_chat_profile("anthropic")

    assert profile.base_url == "https://api.anthropic.com/v1"
    assert profile.default_model == "claude-sonnet-5-5"
    assert profile.extra["anthropic_version"] == "2026-10-21"


def test_anthropic_does_not_offer_embeddings(monkeypatch):
    monkeypatch.setenv("MINI_RAG_EMBEDDING_PROVIDER", "anthropic")

    with pytest.raises(ValueError, match="embeddings"):
        EmbeddingConfig.from_env()


def test_build_chat_uses_the_native_anthropic_client(monkeypatch):
    from mini_rag.infrastructure.outbound.providers.anthropic import AnthropicChatClient

    monkeypatch.setenv("MINI_RAG_CHAT_PROVIDER", "anthropic")
    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "clave")

    client = build_chat(ChatConfig.from_env())

    assert isinstance(client, AnthropicChatClient)


def test_gemini_profiles_use_the_openai_compatible_endpoint():
    chat = get_chat_profile("gemini")
    embeddings = get_embedding_profile("gemini")

    assert chat.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert chat.default_model == "gemini-3.8-flash"
    assert chat.extra == {}
    assert embeddings.base_url == chat.base_url
    assert embeddings.default_model == "gemini-embedding-2-preview"
    assert embeddings.extra == {}


def test_build_gemini_reuses_the_openai_compatible_clients(monkeypatch):
    from mini_rag.infrastructure.outbound.providers.openai_compatible import (
        OpenAIChatClient,
        OpenAIEmbeddingClient,
    )
    from mini_rag.infrastructure.outbound.providers.registry import build_embedder

    monkeypatch.setenv("MINI_RAG_CHAT_PROVIDER", "gemini")
    monkeypatch.setenv("MINI_RAG_CHAT_API_KEY", "clave-chat")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_API_KEY", "clave-embed")

    assert isinstance(build_chat(ChatConfig.from_env()), OpenAIChatClient)
    assert isinstance(build_embedder(EmbeddingConfig.from_env()), OpenAIEmbeddingClient)
