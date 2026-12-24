"""Configuración de las fuentes de documentos.

``MINI_RAG_DOCUMENT`` admite una ruta, varias separadas por coma o una carpeta
con archivos Markdown, de texto plano o PDF.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCUMENT = "documento.md"
SUPPORTED_SUFFIXES = (".markdown", ".md", ".pdf", ".txt")
DEFAULT_CHUNKER = "size"
DEFAULT_CHUNK_MAX_CHARS = 1800
DEFAULT_CHUNK_OVERLAP = 180


@dataclass(frozen=True, slots=True)
class DocumentSourceConfig:
    """Rutas de los documentos que se indexan."""

    paths: tuple[Path, ...]

    @classmethod
    def from_env(cls) -> DocumentSourceConfig:
        return cls(paths=_paths_from(os.getenv("MINI_RAG_DOCUMENT", DEFAULT_DOCUMENT)))


def _paths_from(raw: str) -> tuple[Path, ...]:
    entries = [entry.strip() for entry in raw.split(",") if entry.strip()]
    paths: list[Path] = []
    for entry in entries:
        path = Path(entry)
        if path.is_dir():
            paths.extend(_supported_files(path))
        else:
            paths.append(path)
    if not paths:
        raise ValueError(f"MINI_RAG_DOCUMENT no apunta a ningún documento: {raw!r}")
    names = [path.name for path in paths]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"hay documentos con el mismo nombre: {', '.join(duplicates)}")
    return tuple(paths)


def _supported_files(folder: Path) -> list[Path]:
    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    """Estrategia de troceado leída del entorno."""

    strategy: str = DEFAULT_CHUNKER
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS
    overlap: int = DEFAULT_CHUNK_OVERLAP

    @classmethod
    def from_env(cls) -> ChunkerConfig:
        return cls(
            strategy=os.getenv("MINI_RAG_CHUNKER", DEFAULT_CHUNKER).strip().lower(),
            max_chars=_int_env("MINI_RAG_CHUNK_MAX_CHARS", DEFAULT_CHUNK_MAX_CHARS),
            overlap=_int_env("MINI_RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        )


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} debe ser un entero") from None
