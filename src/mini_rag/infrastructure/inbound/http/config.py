"""Configuración del adaptador HTTP: red y política de autenticación Bearer."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8000
DEFAULT_HTTP_AUTH = "required"


@dataclass(frozen=True, slots=True)
class HttpConfig:
    """Host, puerto y política de autenticación del servidor HTTP."""

    host: str = DEFAULT_HTTP_HOST
    port: int = DEFAULT_HTTP_PORT
    auth_enabled: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("MINI_RAG_HTTP_PORT debe estar entre 1 y 65535")

    @classmethod
    def from_env(cls) -> HttpConfig:
        """Lee la configuración del entorno con valores seguros por defecto."""
        host = os.getenv("MINI_RAG_HTTP_HOST", DEFAULT_HTTP_HOST)
        port = _env_port("MINI_RAG_HTTP_PORT", DEFAULT_HTTP_PORT)
        auth_enabled = _auth_enabled()
        return cls(host=host, port=port, auth_enabled=auth_enabled)


def _env_port(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} debe ser un entero; recibido {raw!r}") from None


def _auth_enabled() -> bool:
    raw = os.getenv("MINI_RAG_HTTP_AUTH", DEFAULT_HTTP_AUTH).strip().lower()
    mode = raw or DEFAULT_HTTP_AUTH
    if mode == "required":
        return True
    if mode == "off":
        return False
    raise ValueError(f"MINI_RAG_HTTP_AUTH debe ser 'required' u 'off'; recibido {mode!r}")
