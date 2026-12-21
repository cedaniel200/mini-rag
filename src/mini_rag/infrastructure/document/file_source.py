"""Lee archivos Markdown locales y los convierte en fragmentos."""

from __future__ import annotations

import hashlib
from pathlib import Path

from mini_rag.domain.models import Chunk
from mini_rag.domain.ports import DocumentSource
from mini_rag.infrastructure.document.markdown_parser import split_markdown


class MarkdownFileSource:
    """``DocumentSource`` que lee un archivo Markdown local."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def name(self) -> str:
        return self._path.name

    def load(self) -> list[Chunk]:
        return split_markdown(self._path.read_text(encoding="utf-8"), source=self.name())

    def digest(self) -> str:
        return hashlib.sha256(self._path.read_bytes()).hexdigest()


_FORMATS: dict[str, type[MarkdownFileSource]] = {
    ".markdown": MarkdownFileSource,
    ".md": MarkdownFileSource,
}


def file_source_for(path: Path) -> DocumentSource:
    """Elige la fuente según la extensión del archivo."""
    source_type = _FORMATS.get(path.suffix.lower())
    if source_type is None:
        formats = ", ".join(sorted(_FORMATS))
        raise ValueError(f"formato no soportado: {path.name}. Formatos: {formats}")
    return source_type(path)
