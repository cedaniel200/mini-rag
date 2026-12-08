"""Lee un archivo Markdown del disco y lo convierte en fragmentos."""

from __future__ import annotations

from pathlib import Path

from mini_rag.domain.models import Chunk
from mini_rag.infrastructure.document.markdown_parser import split_markdown


class MarkdownFileSource:
    """``DocumentSource`` que lee un archivo Markdown local."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> list[Chunk]:
        return split_markdown(self._path.read_text(encoding="utf-8"))
