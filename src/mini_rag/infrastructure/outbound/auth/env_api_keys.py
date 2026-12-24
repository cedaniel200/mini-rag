"""Adaptador de verificación de API keys leídas del entorno."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass

ENV_VAR = "MINI_RAG_HTTP_API_KEY"


@dataclass(frozen=True, slots=True)
class EnvApiKeys:
    """Verifica tokens contra una o varias claves separadas por coma en el entorno."""

    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError(
                "MINI_RAG_HTTP_API_KEY no está definida y la autenticación está activa. "
                "Define al menos una clave o desactívala con MINI_RAG_HTTP_AUTH=off."
            )

    @classmethod
    def from_env(cls) -> EnvApiKeys:
        """Lee las claves de ``MINI_RAG_HTTP_API_KEY`` separadas por coma."""
        raw = os.getenv(ENV_VAR, "")
        keys = tuple(key.strip() for key in raw.split(",") if key.strip())
        if not keys:
            raise ValueError(
                "MINI_RAG_HTTP_API_KEY no está definida y la autenticación está activa. "
                "Define al menos una clave o desactívala con MINI_RAG_HTTP_AUTH=off."
            )
        return cls(keys=keys)

    def verify(self, token: str) -> bool:
        """Compara el token con todas las claves sin cortocircuitar (rotación)."""
        candidate = token.encode("utf-8")
        authorized = False
        for key in self.keys:
            authorized |= secrets.compare_digest(candidate, key.encode("utf-8"))
        return authorized
