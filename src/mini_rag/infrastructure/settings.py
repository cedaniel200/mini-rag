"""Configuración de la aplicación.

Solo lo que es política del caso de uso. Cada adaptador lee su propia
configuración, así que añadir uno nuevo no toca este archivo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_TOP_K = 3


@dataclass(frozen=True, slots=True)
class Settings:
    """Parámetros de la aplicación."""

    top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(top_k=int(os.getenv("MINI_RAG_TOP_K", str(DEFAULT_TOP_K))))
