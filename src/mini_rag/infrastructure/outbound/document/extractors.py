"""Extractores de documentos locales: Markdown, texto plano y PDF.

Cada extractor conoce su formato y devuelve bloques normalizados; trocear esos
bloques es responsabilidad de un ``Chunker``.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from mini_rag.domain.models import Block
from mini_rag.domain.ports import DocumentExtractor
from mini_rag.infrastructure.outbound.document.markdown_parser import extract_markdown_blocks
from mini_rag.infrastructure.outbound.document.text_parser import extract_text_blocks


class _LocalFileExtractor:
    """Lo común a los extractores de archivo: nombre y huella del contenido."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._digest_lock = threading.Lock()
        self._digest_signature: tuple[int, int] | None = None
        self._digest_value: str | None = None

    def name(self) -> str:
        return self._path.name

    def digest(self) -> str:
        """Huella sha256 cacheada por ``(mtime_ns, tamaño)`` del archivo."""
        with self._digest_lock:
            stat = self._path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if signature == self._digest_signature and self._digest_value is not None:
                return self._digest_value
            value = hashlib.sha256(self._path.read_bytes()).hexdigest()
            self._digest_signature = signature
            self._digest_value = value
            return value


class MarkdownFileExtractor(_LocalFileExtractor):
    """``DocumentExtractor`` que lee un archivo Markdown local."""

    def extract(self) -> list[Block]:
        text = self._path.read_text(encoding="utf-8")
        return extract_markdown_blocks(text)


class TextFileExtractor(_LocalFileExtractor):
    """``DocumentExtractor`` que lee un archivo de texto plano."""

    def extract(self) -> list[Block]:
        return extract_text_blocks(self._path.read_text(encoding="utf-8"))


class PdfFileExtractor(_LocalFileExtractor):
    """``DocumentExtractor`` que extrae el texto de un PDF: un bloque por página."""

    def extract(self) -> list[Block]:
        try:
            reader = PdfReader(self._path)
        except PdfReadError as error:
            raise ValueError(f"no se pudo leer el PDF {self.name()}: {error}") from error
        if reader.is_encrypted:
            raise ValueError(f"el PDF {self.name()} está protegido con contraseña")
        blocks: list[Block] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                blocks.append(Block.from_text(section=f"Página {number}", text=text, page=number))
        return blocks


_FORMATS: dict[str, type[_LocalFileExtractor]] = {
    ".markdown": MarkdownFileExtractor,
    ".md": MarkdownFileExtractor,
    ".pdf": PdfFileExtractor,
    ".txt": TextFileExtractor,
}


def file_extractor_for(path: Path) -> DocumentExtractor:
    """Elige el extractor según la extensión del archivo."""
    extractor_type = _FORMATS.get(path.suffix.lower())
    if extractor_type is None:
        formats = ", ".join(sorted(_FORMATS))
        raise ValueError(f"formato no soportado: {path.name}. Formatos: {formats}")
    return extractor_type(path)
