"""Caso de uso: responder una pregunta usando el documento como única fuente."""

from __future__ import annotations

from collections.abc import Iterator

from mini_rag.application.prompt import NO_ANSWER, build_prompt
from mini_rag.domain.models import Answer, Citation, EmbeddingInput
from mini_rag.domain.ports import ChunkIndex, Embedder, LanguageModel


class AskQuestion:
    """Recupera los fragmentos más cercanos y pide al modelo que responda con ellos."""

    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        model: LanguageModel,
        top_k: int = 3,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k debe ser al menos 1")
        self._index = index
        self._embedder = embedder
        self._model = model
        self._top_k = top_k

    def __call__(self, question: str) -> Answer:
        prepared = self._prepare(question)
        if prepared is None:
            return Answer(text=NO_ANSWER)

        prompt, citations = prepared
        return Answer(text=self._model.complete(prompt), citations=citations)

    def stream(self, question: str) -> tuple[tuple[Citation, ...], Iterator[str]]:
        """Devuelve las citas y un iterador con los fragmentos de la respuesta."""
        prepared = self._prepare(question)
        if prepared is None:
            return (), iter((NO_ANSWER,))

        prompt, citations = prepared
        return citations, self._model.stream(prompt)

    def _prepare(self, question: str) -> tuple[str, tuple[Citation, ...]] | None:
        if not question.strip():
            raise ValueError("la pregunta no puede estar vacía")

        vector = self._embedder.embed_query(EmbeddingInput.from_text(question))
        retrieved = self._index.search(vector, limit=self._top_k)
        if not retrieved:
            return None

        citations = tuple(Citation.from_retrieved(item) for item in retrieved)
        prompt = build_prompt(question, [item.chunk for item in retrieved])
        return prompt, citations
