import pytest

from mini_rag.infrastructure.providers.config import ClientConfig
from mini_rag.infrastructure.providers.profile import get_profile


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "MINI_RAG_PROVIDER",
        "MINI_RAG_API_KEY",
        "NVIDIA_API_KEY",
        "MINI_RAG_BASE_URL",
        "MINI_RAG_MODEL",
        "MINI_RAG_EMBEDDING_MODEL",
        "MINI_RAG_TEMPERATURE",
        "MINI_RAG_TOP_P",
    ):
        monkeypatch.delenv(name, raising=False)


def test_reads_the_defaults_from_the_profile(monkeypatch):
    monkeypatch.setenv("MINI_RAG_API_KEY", "clave")

    config = ClientConfig.from_env()

    assert config.provider.name == "nvidia"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.chat_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert config.embedding_model == "nvidia/nemotron-3.5-embed-8b"
    assert config.temperature == 1.0
    assert config.top_p == 0.95


def test_accepts_the_legacy_nvidia_key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "clave")

    assert ClientConfig.from_env().api_key == "clave"


def test_prefers_the_generic_key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "vieja")
    monkeypatch.setenv("MINI_RAG_API_KEY", "nueva")

    assert ClientConfig.from_env().api_key == "nueva"


def test_rejects_a_missing_api_key():
    with pytest.raises(ValueError):
        ClientConfig.from_env()


def test_overrides_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINI_RAG_API_KEY", "clave")
    monkeypatch.setenv("MINI_RAG_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("MINI_RAG_MODEL", "otro/chat")
    monkeypatch.setenv("MINI_RAG_EMBEDDING_MODEL", "otro/embed")
    monkeypatch.setenv("MINI_RAG_TEMPERATURE", "0.2")
    monkeypatch.setenv("MINI_RAG_TOP_P", "0.8")

    config = ClientConfig.from_env()

    assert config.base_url == "http://localhost:11434/v1"
    assert config.chat_model == "otro/chat"
    assert config.embedding_model == "otro/embed"
    assert config.temperature == 0.2
    assert config.top_p == 0.8


def test_rejects_an_unknown_provider(monkeypatch):
    monkeypatch.setenv("MINI_RAG_PROVIDER", "otro")

    with pytest.raises(ValueError) as error:
        ClientConfig.from_env()

    assert "nvidia" in str(error.value)


def test_chat_model_reads_from_env_without_key(monkeypatch):
    monkeypatch.setenv("MINI_RAG_MODEL", "otro/chat")

    assert ClientConfig.chat_model_from_env() == "otro/chat"


def test_profile_is_looked_up_case_insensitive():
    profile = get_profile(" NVIDIA ")

    assert profile.name == "nvidia"
    assert profile.chat_extra == {"chat_template_kwargs": {"enable_thinking": False}}
    assert profile.embedding_extra["input_type"] == "query"
