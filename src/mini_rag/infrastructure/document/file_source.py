"""Fuentes de documento locales: Markdown, texto plano y PDF."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from mini_rag.domain.models import Chunk
from mini_rag.domain.ports import DocumentSource
from mini_rag.infrastructure.document.markdown_parser import split_markdown
from mini_rag.infrastructure.document.text_parser import split_plain_text


class _LocalFileSource:
    """Lo común a las fuentes de archivo: nombre y huella del contenido."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def name(self) -> str:
        return self._path.name

    def digest(self) -> str:
        return hashlib.sha256(self._path.read_bytes()).hexdigest()


class MarkdownFileSource(_LocalFileSource):
    """``DocumentSource`` que lee un archivo Markdown local."""

    def load(self) -> list[Chunk]:
        return split_markdown(self._path.read_text(encoding="utf-8"), source=self.name())


class TextFileSource(_LocalFileSource):
    """``DocumentSource`` que lee un archivo de texto plano."""

    def load(self) -> list[Chunk]:
        return split_plain_text(self._path.read_text(encoding="utf-8"), source=self.name())


class PdfFileSource(_LocalFileSource):
    """``DocumentSource`` que extrae el texto de un PDF: una sección por página."""

    def load(self) -> list[Chunk]:
        try:
            reader = PdfReader(self._path)
        except PdfReadError as error:
            raise ValueError(f"no se pudo leer el PDF {self.name()}: {error}") from error
        if reader.is_encrypted:
            raise ValueError(f"el PDF {self.name()} está protegido con contraseña")
        chunks: list[Chunk] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                chunks.append(
                    Chunk.from_text(
                        source=self.name(),
                        section=f"Página {number}",
                        text=text,
                        page=number,
                    )
                )
        return chunks


_FORMATS: dict[str, type[_LocalFileSource]] = {
    ".markdown": MarkdownFileSource,
    ".md": MarkdownFileSource,
    ".pdf": PdfFileSource,
    ".txt": TextFileSource,
}


def file_source_for(path: Path) -> DocumentSource:
    """Elige la fuente según la extensión del archivo."""
    source_type = _FORMATS.get(path.suffix.lower())
    if source_type is None:
        formats = ", ".join(sorted(_FORMATS))
        raise ValueError(f"formato no soportado: {path.name}. Formatos: {formats}")
    return source_type(path)
