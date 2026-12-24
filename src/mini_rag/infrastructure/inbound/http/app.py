"""Aplicación HTTP: expone los casos de uso de mini-rag."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from mini_rag import __version__
from mini_rag.application.ask_question import AskQuestion
from mini_rag.domain.models import Citation
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_ask

_SCORE_DECIMALS = 6


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class MediaResponse(BaseModel):
    kind: str
    mime_type: str
    digest: str
    name: str = ""


class CitationResponse(BaseModel):
    id: str
    source: str
    section: str
    text: str
    page: int | None = None
    media: list[MediaResponse] = Field(default_factory=list)
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]


def create_app(ask_factory: Callable[[], AskQuestion] | None = None) -> FastAPI:
    """Crea la app; ``ask_factory`` permite inyectar el caso de uso en pruebas."""
    factory = ask_factory or _default_ask
    app = FastAPI(title="mini-rag", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> dict[str, object]:
        ask_question = factory()
        try:
            answer = ask_question(request.question)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "answer": answer.text,
            "citations": [_citation_payload(citation) for citation in answer.citations],
        }

    @app.post("/chat")
    def chat(request: AskRequest) -> StreamingResponse:
        ask_question = factory()
        try:
            citations, tokens = ask_question.stream(request.question)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return StreamingResponse(
            _events(citations, tokens),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _default_ask() -> AskQuestion:
    return build_ask(Settings.from_env())


def _citation_payload(citation: Citation) -> dict[str, object]:
    return {
        "id": citation.chunk_id,
        "source": citation.source,
        "section": citation.section,
        "text": citation.text,
        "page": citation.page,
        "media": [
            {
                "kind": media.kind,
                "mime_type": media.mime_type,
                "digest": media.digest,
                "name": media.name,
            }
            for media in citation.media
        ],
        "score": round(citation.score, _SCORE_DECIMALS),
    }


def _events(citations: Sequence[Citation], tokens: Iterator[str]) -> Iterator[str]:
    yield _sse("citations", [_citation_payload(citation) for citation in citations])
    try:
        for token in tokens:
            if token:
                yield _sse("token", {"text": token})
    except Exception as error:
        yield _sse("error", {"detail": str(error)})
        return
    yield _sse("done", {})


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
