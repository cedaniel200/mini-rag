import pytest

from mini_rag.infrastructure.nvidia.config import NvidiaConfig


def test_reads_the_defaults(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "clave")
    for name in (
        "MINI_RAG_MODEL",
        "MINI_RAG_EMBEDDING_MODEL",
        "MINI_RAG_TEMPERATURE",
        "MINI_RAG_TOP_P",
        "MINI_RAG_ENABLE_THINKING",
    ):
        monkeypatch.delenv(name, raising=False)

    config = NvidiaConfig.from_env()

    assert config.chat_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert config.embedding_model == "nvidia/nemotron-3.5-embed-8b"
    assert config.enable_thinking is False
    assert config.temperature == 1.0
    assert config.top_p == 0.95


def test_rejects_a_missing_api_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    with pytest.raises(ValueError):
        NvidiaConfig.from_env()
