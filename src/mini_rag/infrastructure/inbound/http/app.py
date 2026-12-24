"""Aplicación HTTP: expone los casos de uso de mini-rag."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from mini_rag import __version__
from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import Citation
from mini_rag.domain.ports import ApiKeyVerifier
from mini_rag.infrastructure.inbound.http.config import HttpConfig
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import (
    AskRuntime,
    build_api_key_verifier,
    build_ask_runtime,
)

_SCORE_DECIMALS = 6
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
logger = logging.getLogger("mini_rag.http")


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


def create_app(
    runtime_factory: Callable[[], AskRuntime] | None = None,
    http_config: HttpConfig | None = None,
    api_key_verifier: ApiKeyVerifier | None = None,
) -> FastAPI:
    """Crea la app; los parámetros permiten inyectar runtime y verificador en pruebas."""
    config = http_config or HttpConfig.from_env()
    factory = runtime_factory or _default_runtime
    verifier = api_key_verifier
    if config.auth_enabled and verifier is None:
        verifier = build_api_key_verifier()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        runtime = factory()
        application.state.runtime = runtime
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(title="mini-rag", version=__version__, lifespan=lifespan)
    app.state.http_config = config
    app.state.api_key_verifier = verifier

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        request_id = _request_id(request)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            _log_request(request, request_id, 500, started, exc_info=True)
            raise
        response.headers["X-Request-ID"] = request_id
        _log_request(request, request_id, response.status_code, started)
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(http_request: Request) -> JSONResponse:
        runtime = _runtime(http_request)
        try:
            runtime.check_ready()
        except StaleIndexError as error:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "detail": str(error)},
            )
        except Exception:
            logger.exception("la comprobación de readiness falló")
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "detail": "dependencia no disponible"},
            )
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(_authorize)])
    def ask(request: AskRequest, http_request: Request) -> dict[str, object]:
        _ensure_question(request.question)
        runtime = _runtime(http_request)
        _ensure_fresh(runtime)
        try:
            answer = runtime.ask(request.question)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except requests.RequestException as error:
            raise _provider_error(error) from error
        return {
            "answer": answer.text,
            "citations": [_citation_payload(citation) for citation in answer.citations],
        }

    @app.post("/chat", dependencies=[Depends(_authorize)])
    def chat(request: AskRequest, http_request: Request) -> StreamingResponse:
        _ensure_question(request.question)
        runtime = _runtime(http_request)
        _ensure_fresh(runtime)
        try:
            citations, tokens = runtime.ask.stream(request.question)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except requests.RequestException as error:
            raise _provider_error(error) from error
        return StreamingResponse(
            _events(citations, tokens),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _default_runtime() -> AskRuntime:
    return build_ask_runtime(Settings.from_env())


def _runtime(request: Request) -> AskRuntime:
    runtime: AskRuntime = request.app.state.runtime
    return runtime


def _authorize(request: Request) -> None:
    config: HttpConfig = request.app.state.http_config
    if not config.auth_enabled:
        return
    header = request.headers.get("Authorization", "")
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise _unauthorized()
    token = parts[1].strip()
    verifier: ApiKeyVerifier | None = request.app.state.api_key_verifier
    if not token or verifier is None or not verifier.verify(token):
        raise _unauthorized()


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="no autorizado",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _request_id(request: Request) -> str:
    incoming = request.headers.get("X-Request-ID", "")
    if _REQUEST_ID_PATTERN.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


def _log_request(
    request: Request,
    request_id: str,
    status: int,
    started: float,
    *,
    exc_info: bool = False,
) -> None:
    """Registra una línea JSON sin cuerpo, query, headers ni tokens."""
    payload = {
        "event": "http_request",
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": status,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    logger.info(json.dumps(payload, ensure_ascii=False), exc_info=exc_info)


def _ensure_question(question: str) -> None:
    if not question.strip():
        raise HTTPException(status_code=400, detail="la pregunta no puede estar vacía")


def _ensure_fresh(runtime: AskRuntime) -> None:
    try:
        runtime.freshness()
    except StaleIndexError as error:
        raise HTTPException(
            status_code=409,
            detail=f"{error}. Ejecuta `mini-rag-ingest`.",
        ) from error


def _provider_error(error: requests.RequestException) -> HTTPException:
    if isinstance(error, requests.Timeout):
        return HTTPException(status_code=504, detail="tiempo de espera agotado del proveedor")
    return HTTPException(status_code=502, detail="fallo del proveedor")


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
