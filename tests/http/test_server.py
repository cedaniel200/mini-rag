import logging

import pytest

from mini_rag.infrastructure.inbound.http import server


def test_parse_log_level_is_case_insensitive():
    assert server.parse_log_level("debug") == logging.DEBUG
    assert server.parse_log_level(" INFO ") == logging.INFO


def test_parse_log_level_rejects_unknown_values():
    with pytest.raises(ValueError, match="MINI_RAG_LOG_LEVEL"):
        server.parse_log_level("ruidoso")


def test_configure_logging_sets_the_mini_rag_level(monkeypatch):
    monkeypatch.setenv("MINI_RAG_LOG_LEVEL", "WARNING")
    logger = logging.getLogger("mini_rag")
    previous = logger.level
    try:
        server.configure_logging()
        assert logger.level == logging.WARNING
    finally:
        logger.setLevel(previous)


def test_main_exits_with_clear_error_when_config_is_invalid(monkeypatch):
    monkeypatch.setattr(server, "load_dotenv", lambda: None)
    monkeypatch.setenv("MINI_RAG_HTTP_PORT", "mucho")

    with pytest.raises(SystemExit, match="MINI_RAG_HTTP_PORT"):
        server.main()


def test_main_exits_with_clear_error_when_the_api_key_is_missing(monkeypatch):
    monkeypatch.setattr(server, "load_dotenv", lambda: None)
    monkeypatch.delenv("MINI_RAG_HTTP_PORT", raising=False)
    monkeypatch.setenv("MINI_RAG_HTTP_AUTH", "required")
    monkeypatch.delenv("MINI_RAG_HTTP_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="MINI_RAG_HTTP_API_KEY"):
        server.main()
