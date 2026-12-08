"""Configuración del adaptador de documentos Markdown."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCUMENT = "documento.md"


@dataclass(frozen=True, slots=True)
class MarkdownSourceConfig:
    """Ruta del documento que se indexa."""

    path: Path

    @classmethod
    def from_env(cls) -> MarkdownSourceConfig:
        return cls(path=Path(os.getenv("MINI_RAG_DOCUMENT", DEFAULT_DOCUMENT)))
