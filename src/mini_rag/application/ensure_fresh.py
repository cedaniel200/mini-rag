"""Caso de uso: comprobar que el índice corresponde al documento."""

from __future__ import annotations

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.ports import DocumentSource, IndexManifest


class EnsureIndexFresh:
    """Impide responder con un índice que no corresponde al documento."""

    def __init__(self, source: DocumentSource, manifest: IndexManifest) -> None:
        self._source = source
        self._manifest = manifest

    def __call__(self) -> None:
        if self._manifest.digest() != self._source.digest():
            raise StaleIndexError("el documento cambió; ejecuta `mini-rag ingest`")
