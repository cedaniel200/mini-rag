"""Punto de composición: construye los casos de uso a partir de la configuración.

Cada adaptador lee su propia configuración; aquí solo se ensamblan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mini_rag.application.ask_question import AskQuestion
from mini_rag.application.ensure_fresh import EnsureIndexFresh
from mini_rag.application.ingest_document import IngestDocument
from mini_rag.application.retrieve_chunks import RetrieveChunks
from mini_rag.domain.models import EmbeddingIdentity, IngestionStep
from mini_rag.domain.ports import (
    ApiKeyVerifier,
    Chunker,
    ChunkIndex,
    DocumentExtractor,
    Embedder,
)
from mini_rag.infrastructure.outbound.auth.env_api_keys import EnvApiKeys
from mini_rag.infrastructure.outbound.cache.embeddings import (
    CachedEmbedder,
    EmbeddingCacheConfig,
    SqliteEmbeddingCache,
)
from mini_rag.infrastructure.outbound.document.chunkers import build_chunker
from mini_rag.infrastructure.outbound.document.config import ChunkerConfig, DocumentSourceConfig
from mini_rag.infrastructure.outbound.document.extractors import file_extractor_for
from mini_rag.infrastructure.outbound.index.config import ManifestConfig, VectorStoreConfig
from mini_rag.infrastructure.outbound.index.factory import build_vector_store
from mini_rag.infrastructure.outbound.index.manifest import JsonManifest
from mini_rag.infrastructure.outbound.providers.config import ChatConfig, EmbeddingConfig
from mini_rag.infrastructure.outbound.providers.registry import build_chat, build_embedder
from mini_rag.infrastructure.settings import Settings


@dataclass(slots=True)
class AskRuntime:
    """Servicios de consulta que comparten índice y se liberan juntos."""

    ask: AskQuestion
    freshness: EnsureIndexFresh
    index: ChunkIndex | None = field(default=None, repr=False)

    def check_ready(self) -> None:
        """Comprueba frescura y que el índice responde a la dependencia."""
        self.freshness()
        if self.index is not None:
            self.index.ping()

    def close(self) -> None:
        """Libera los recursos del índice compartido."""
        if self.index is not None:
            self.index.close()


def build_ingest(settings: Settings) -> IngestDocument:
    """Caso de uso que vectoriza los documentos y guarda el índice."""
    store_config = VectorStoreConfig.from_env()
    embedding = EmbeddingConfig.from_env()
    identity = _embedding_identity(embedding)
    manifest_dir = ManifestConfig.from_env().directory
    chunker = build_chunker(ChunkerConfig.from_env())
    return IngestDocument(
        sources=_sources(),
        chunker=chunker,
        embedder=_with_embedding_cache(build_embedder(embedding), identity, manifest_dir),
        index=build_vector_store(store_config),
        manifest=JsonManifest(manifest_dir),
        embedding=identity,
        ingestion_pipeline=_ingestion_pipeline(chunker, store_config),
    )


def build_ask(settings: Settings) -> AskQuestion:
    """Caso de uso que responde con el índice guardado."""
    index = build_vector_store(VectorStoreConfig.from_env())
    try:
        return _build_ask(settings, index, EmbeddingConfig.from_env())
    except BaseException:
        index.close()
        raise


def build_ask_runtime(settings: Settings) -> AskRuntime:
    """Construye una sola vez el índice y los servicios de consulta que lo comparten."""
    store_config = VectorStoreConfig.from_env()
    index = build_vector_store(store_config)
    try:
        embedding = EmbeddingConfig.from_env()
        ask = _build_ask(settings, index, embedding)
        freshness = _freshness(store_config, embedding)
    except BaseException:
        index.close()
        raise
    return AskRuntime(ask=ask, freshness=freshness, index=index)


def _build_ask(settings: Settings, index: ChunkIndex, embedding: EmbeddingConfig) -> AskQuestion:
    return AskQuestion(
        index=index,
        embedder=build_embedder(embedding),
        model=build_chat(ChatConfig.from_env()),
        top_k=settings.top_k,
    )


def build_api_key_verifier() -> ApiKeyVerifier:
    """Verificador de API keys del HTTP; punto de sustitución por otro adaptador."""
    return EnvApiKeys.from_env()


def build_retrieve(settings: Settings) -> RetrieveChunks:
    """Caso de uso que recupera fragmentos, sin llamar al modelo."""
    return RetrieveChunks(
        index=build_vector_store(VectorStoreConfig.from_env()),
        embedder=build_embedder(EmbeddingConfig.from_env()),
        top_k=settings.top_k,
    )


def build_freshness_check(settings: Settings) -> EnsureIndexFresh:
    """Comprueba que el índice corresponde a los documentos, modelo y pipeline actuales."""
    return _freshness(VectorStoreConfig.from_env(), EmbeddingConfig.from_env())


def _freshness(store_config: VectorStoreConfig, embedding: EmbeddingConfig) -> EnsureIndexFresh:
    chunker = build_chunker(ChunkerConfig.from_env())
    return EnsureIndexFresh(
        _sources(),
        JsonManifest(ManifestConfig.from_env().directory),
        _embedding_identity(embedding),
        _ingestion_pipeline(chunker, store_config),
    )


def _sources() -> tuple[DocumentExtractor, ...]:
    return tuple(file_extractor_for(path) for path in DocumentSourceConfig.from_env().paths)


def _with_embedding_cache(
    embedder: Embedder,
    identity: EmbeddingIdentity,
    manifest_dir: Path,
) -> Embedder:
    cache_config = EmbeddingCacheConfig.from_env(manifest_dir)
    if cache_config.path is None:
        return embedder
    return CachedEmbedder(
        embedder,
        SqliteEmbeddingCache(cache_config.path),
        identity=identity,
    )


def _embedding_identity(config: EmbeddingConfig) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        provider=config.provider.name,
        model=config.model,
        modalities=config.provider.modalities,
        metric=config.metric,
    )


def _ingestion_pipeline(
    chunker: Chunker, store_config: VectorStoreConfig
) -> tuple[IngestionStep, ...]:
    return (
        IngestionStep(name="chunker", fingerprint=chunker.fingerprint()),
        IngestionStep(name="vector_store", fingerprint=store_config.fingerprint()),
    )
