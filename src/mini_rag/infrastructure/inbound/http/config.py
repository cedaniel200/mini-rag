"""Configuración del adaptador HTTP: red y autenticación Bearer."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass

DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8000
DEFAULT_HTTP_AUTH = "required"


@dataclass(frozen=True, slots=True)
class HttpConfig:
    """Host, puerto y claves de acceso del servidor HTTP."""

    host: str = DEFAULT_HTTP_HOST
    port: int = DEFAULT_HTTP_PORT
    auth_enabled: bool = True
    api_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("MINI_RAG_HTTP_PORT debe estar entre 1 y 65535")
        if self.auth_enabled and not self.api_keys:
            raise ValueError(
                "MINI_RAG_HTTP_API_KEY no está definida y la autenticación está activa. "
                "Define al menos una clave o desactívala con MINI_RAG_HTTP_AUTH=off."
            )

    @classmethod
    def from_env(cls) -> HttpConfig:
        """Lee la configuración del entorno con valores seguros por defecto."""
        host = os.getenv("MINI_RAG_HTTP_HOST", DEFAULT_HTTP_HOST)
        port = _env_port("MINI_RAG_HTTP_PORT", DEFAULT_HTTP_PORT)
        auth_enabled = _auth_enabled()
        api_keys = _api_keys()
        return cls(host=host, port=port, auth_enabled=auth_enabled, api_keys=api_keys)

    def is_authorized(self, token: str) -> bool:
        """Compara el token con todas las claves configuradas sin cortocircuitar."""
        if not self.auth_enabled:
            return True
        candidate = token.encode("utf-8")
        authorized = False
        for key in self.api_keys:
            authorized |= secrets.compare_digest(candidate, key.encode("utf-8"))
        return authorized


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


def _api_keys() -> tuple[str, ...]:
    raw = os.getenv("MINI_RAG_HTTP_API_KEY", "")
    return tuple(key.strip() for key in raw.split(",") if key.strip())
