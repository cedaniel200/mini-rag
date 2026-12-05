"""Use case: answer a question with the document as the only source."""

from __future__ import annotations

from mini_rag.application.prompt import NO_ANSWER, build_prompt
from mini_rag.domain.models import Answer
from mini_rag.domain.ports import ChunkIndex, Embedder, LanguageModel


class AskQuestion:
    """Retrieve the closest chunks and ask the model to answer with them."""

    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        model: LanguageModel,
        top_k: int = 3,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._index = index
        self._embedder = embedder
        self._model = model
        self._top_k = top_k

    def __call__(self, question: str) -> Answer:
        if not question.strip():
            raise ValueError("question cannot be empty")

        vector = self._embedder.embed([question])[0]
        retrieved = self._index.search(vector, limit=self._top_k)
        if not retrieved:
            return Answer(text=NO_ANSWER, sources=())

        prompt = build_prompt(question, [item.chunk for item in retrieved])
        text = self._model.complete(prompt)
        sources = tuple(dict.fromkeys(item.chunk.section for item in retrieved))
        return Answer(text=text, sources=sources)
