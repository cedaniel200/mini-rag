from pathlib import Path

import pytest

from mini_rag.infrastructure.settings import Settings


def test_reads_the_defaults(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "clave")
    monkeypatch.delenv("MINI_RAG_MODEL", raising=False)
    monkeypatch.delenv("MINI_RAG_INDEX_DIR", raising=False)

    settings = Settings.from_env()

    assert settings.chat_model == "nvidia/nemotron-3-super-120b-a12b"
    assert settings.enable_thinking is False
    assert settings.index_dir == Path("index")


def test_rejects_a_missing_api_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    with pytest.raises(ValueError):
        Settings.from_env()
