"""Punto de composición: construye los casos de uso a partir de la configuración."""

from __future__ import annotations

from mini_rag.application.ask_question import AskQuestion
from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.application.ingest_document import IngestDocument
from mini_rag.infrastructure.document.file_source import MarkdownFileSource
from mini_rag.infrastructure.index.manifest import JsonManifest
from mini_rag.infrastructure.index.numpy_index import NumpyIndex
from mini_rag.infrastructure.nvidia.client import NvidiaClient
from mini_rag.infrastructure.settings import Settings


def build_ingest(settings: Settings) -> IngestDocument:
    """Caso de uso que vectoriza el documento y guarda el índice."""
    return IngestDocument(
        source=_source(settings),
        embedder=_client(settings),
        index=NumpyIndex(settings.index_dir),
        manifest=JsonManifest(settings.index_dir),
    )


def build_ask(settings: Settings) -> AskQuestion:
    """Caso de uso que responde con el índice guardado."""
    client = _client(settings)
    return AskQuestion(
        index=NumpyIndex(settings.index_dir),
        embedder=client,
        model=client,
        top_k=settings.top_k,
    )


def build_freshness_check(settings: Settings) -> EnsureIndexFresh:
    """Comprueba que el índice corresponde al documento actual."""
    return EnsureIndexFresh(_source(settings), JsonManifest(settings.index_dir))


def _source(settings: Settings) -> MarkdownFileSource:
    return MarkdownFileSource(settings.document_path)


def _client(settings: Settings) -> NvidiaClient:
    return NvidiaClient(
        api_key=settings.api_key,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        temperature=settings.temperature,
        top_p=settings.top_p,
        enable_thinking=settings.enable_thinking,
    )
