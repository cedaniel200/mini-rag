"""Configuración del adaptador de índice en disco."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_INDEX_DIR = "index"


@dataclass(frozen=True, slots=True)
class NumpyIndexConfig:
    """Carpeta donde se guarda el índice."""

    path: Path

    @classmethod
    def from_env(cls) -> NumpyIndexConfig:
        return cls(path=Path(os.getenv("MINI_RAG_INDEX_DIR", DEFAULT_INDEX_DIR)))
