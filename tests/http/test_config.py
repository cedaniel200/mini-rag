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
    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        HttpConfig()


def test_rejects_invalid_port():
    with pytest.raises(ValueError, match="65535"):
        HttpConfig(port=0, auth_enabled=False)
    with pytest.raises(ValueError, match="65535"):
        HttpConfig(port=70000, auth_enabled=False)


def test_from_env_reads_host_port_and_keys(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_HOST", "0.0.0.0")
    monkeypatch.setenv("MINI_RAG_HTTP_PORT", "9000")
    monkeypatch.setenv("MINI_RAG_HTTP_API_KEY", " uno, dos , ,tres ")

    config = HttpConfig.from_env()

    assert (config.host, config.port, config.auth_enabled) == ("0.0.0.0", 9000, True)
    assert config.api_keys == ("uno", "dos", "tres")


def test_from_env_defaults_to_required_auth_and_needs_a_key(monkeypatch):
    _clear_http_env(monkeypatch)

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        HttpConfig.from_env()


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
    assert config.api_keys == ()
    assert config.is_authorized("cualquier-cosa") is True


def test_from_env_rejects_unknown_auth_mode(monkeypatch):
    _clear_http_env(monkeypatch)
    monkeypatch.setenv("MINI_RAG_HTTP_AUTH", "opcional")

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_AUTH"):
        HttpConfig.from_env()


def test_is_authorized_accepts_any_key_and_rejects_others():
    config = HttpConfig(api_keys=("vieja", "nueva"))

    assert config.is_authorized("vieja") is True
    assert config.is_authorized("nueva") is True
    assert config.is_authorized("otra") is False
    assert config.is_authorized("") is False
