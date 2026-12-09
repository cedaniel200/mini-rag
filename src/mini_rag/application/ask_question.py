"""Caso de uso: responder una pregunta usando el documento como única fuente."""

from __future__ import annotations

from mini_rag.application.prompt import NO_ANSWER, build_prompt
from mini_rag.domain.models import Answer, Citation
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
        if not question.strip():
            raise ValueError("la pregunta no puede estar vacía")

        vector = self._embedder.embed([question])[0]
        retrieved = self._index.search(vector, limit=self._top_k)
        if not retrieved:
            return Answer(text=NO_ANSWER)

        prompt = build_prompt(question, [item.chunk for item in retrieved])
        text = self._model.complete(prompt)
        citations = tuple(
            Citation(
                chunk_id=item.chunk.id,
                section=item.chunk.section,
                text=item.chunk.text,
                score=item.score,
            )
            for item in retrieved
        )
        return Answer(text=text, citations=citations)
