"""Punto de composición: construye los casos de uso a partir de la configuración.

Cada adaptador lee su propia configuración; aquí solo se ensamblan.
"""

from __future__ import annotations

from mini_rag.application.ask_question import AskQuestion
from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.application.ingest_document import IngestDocument
from mini_rag.application.retrieve_chunks import RetrieveChunks
from mini_rag.domain.models import EmbeddingIdentity, IngestionStep
from mini_rag.domain.ports import Chunker, DocumentExtractor
from mini_rag.infrastructure.document.chunkers import build_chunker
from mini_rag.infrastructure.document.config import ChunkerConfig, DocumentSourceConfig
from mini_rag.infrastructure.document.extractors import file_extractor_for
from mini_rag.infrastructure.index.config import ManifestConfig, VectorStoreConfig
from mini_rag.infrastructure.index.factory import build_vector_store
from mini_rag.infrastructure.index.manifest import JsonManifest
from mini_rag.infrastructure.providers.config import ChatConfig, EmbeddingConfig
from mini_rag.infrastructure.providers.openai_compatible import (
    OpenAIChatClient,
    OpenAIEmbeddingClient,
)
from mini_rag.infrastructure.settings import Settings


def build_ingest(settings: Settings) -> IngestDocument:
    """Caso de uso que vectoriza los documentos y guarda el índice."""
    store_config = VectorStoreConfig.from_env()
    embedding = EmbeddingConfig.from_env()
    chunker = build_chunker(ChunkerConfig.from_env())
    return IngestDocument(
        sources=_sources(),
        chunker=chunker,
        embedder=OpenAIEmbeddingClient.from_config(embedding),
        index=build_vector_store(store_config),
        manifest=JsonManifest(ManifestConfig.from_env().directory),
        embedding=_embedding_identity(embedding),
        ingestion_pipeline=_ingestion_pipeline(chunker, store_config),
    )


def build_ask(settings: Settings) -> AskQuestion:
    """Caso de uso que responde con el índice guardado."""
    return AskQuestion(
        index=build_vector_store(VectorStoreConfig.from_env()),
        embedder=OpenAIEmbeddingClient.from_config(EmbeddingConfig.from_env()),
        model=OpenAIChatClient.from_config(ChatConfig.from_env()),
        top_k=settings.top_k,
    )


def build_retrieve(settings: Settings) -> RetrieveChunks:
    """Caso de uso que recupera fragmentos, sin llamar al modelo."""
    return RetrieveChunks(
        index=build_vector_store(VectorStoreConfig.from_env()),
        embedder=OpenAIEmbeddingClient.from_config(EmbeddingConfig.from_env()),
        top_k=settings.top_k,
    )


def build_freshness_check(settings: Settings) -> EnsureIndexFresh:
    """Comprueba que el índice corresponde a los documentos, modelo y pipeline actuales."""
    store_config = VectorStoreConfig.from_env()
    chunker = build_chunker(ChunkerConfig.from_env())
    return EnsureIndexFresh(
        _sources(),
        JsonManifest(ManifestConfig.from_env().directory),
        _embedding_identity(EmbeddingConfig.from_env()),
        _ingestion_pipeline(chunker, store_config),
    )


def _sources() -> tuple[DocumentExtractor, ...]:
    return tuple(file_extractor_for(path) for path in DocumentSourceConfig.from_env().paths)


def _embedding_identity(config: EmbeddingConfig) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        provider=config.provider.name,
        model=config.model,
        modalities=config.provider.modalities,
    )


def _ingestion_pipeline(
    chunker: Chunker, store_config: VectorStoreConfig
) -> tuple[IngestionStep, ...]:
    return (
        IngestionStep(name="chunker", fingerprint=chunker.fingerprint()),
        IngestionStep(name="vector_store", fingerprint=store_config.fingerprint()),
    )
