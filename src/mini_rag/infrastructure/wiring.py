"""Punto de composición: construye la app a partir de la configuración."""

from __future__ import annotations

from mini_rag.application.ask_question import AskQuestion
from mini_rag.infrastructure.document.file_source import MarkdownFileSource
from mini_rag.infrastructure.index.numpy_index import NumpyIndex
from mini_rag.infrastructure.nvidia.client import NvidiaClient
from mini_rag.infrastructure.settings import Settings


def build_app(settings: Settings) -> AskQuestion:
    """Carga el documento, lo indexa y devuelve el caso de uso."""
    source = MarkdownFileSource(settings.document_path)
    chunks = source.load()
    if not chunks:
        raise ValueError(f"el documento no tiene contenido: {settings.document_path}")

    client = NvidiaClient(
        api_key=settings.api_key,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        temperature=settings.temperature,
        top_p=settings.top_p,
        enable_thinking=settings.enable_thinking,
    )
    index = NumpyIndex()
    index.add(chunks, client.embed([chunk.text for chunk in chunks], input_type="passage"))

    return AskQuestion(index=index, embedder=client, model=client, top_k=settings.top_k)
