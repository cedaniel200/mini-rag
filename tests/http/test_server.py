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
