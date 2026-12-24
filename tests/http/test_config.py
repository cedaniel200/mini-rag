import pytest

from mini_rag.infrastructure.inbound.http.config import (
    DEFAULT_HTTP_AUTH,
    DEFAULT_HTTP_HOST,
    DEFAULT_HTTP_PORT,
    HttpConfig,
)


def _clear_http_env(monkeypatch):
    for name in (
        "MINI_RAG_HTTP_HOST",
        "MINI_RAG_HTTP_PORT",
        "MINI_RAG_HTTP_AUTH",
        "MINI_RAG_HTTP_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_secure():
    assert (DEFAULT_HTTP_HOST, DEFAULT_HTTP_PORT, DEFAULT_HTTP_AUTH) == (
        "127.0.0.1",
        8000,
        "required",
    )
    config = HttpConfig()
    assert (config.host, config.port, config.auth_enabled) == ("127.0.0.1", 8000, True)


def test_rejects_invalid_port():
    with pytest.raises(ValueError, match="65535"):
        HttpConfig(port=0)
    with pytest.raises(ValueError, match="65535"):
        HttpConfig(port=70000)


def test_from_env_reads_host_port_and_auth(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_HOST", "0.0.0.0")
    monkeypatch.setenv("MINI_RAG_HTTP_PORT", "9000")

    config = HttpConfig.from_env()

    assert (config.host, config.port, config.auth_enabled) == ("0.0.0.0", 9000, True)


def test_from_env_does_not_require_an_api_key(monkeypatch):
    _clear_http_env(monkeypatch)

    config = HttpConfig.from_env()

    assert (config.host, config.port, config.auth_enabled) == ("127.0.0.1", 8000, True)


def test_from_env_rejects_non_integer_port(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_PORT", "mucho")

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_PORT"):
        HttpConfig.from_env()


def test_from_env_accepts_auth_off_without_keys(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_AUTH", "off")

    config = HttpConfig.from_env()

    assert config.auth_enabled is False


def test_from_env_rejects_unknown_auth_mode(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_AUTH", "opcional")

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_AUTH"):
        HttpConfig.from_env()
