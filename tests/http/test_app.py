import json
import logging
import re
from contextlib import contextmanager

import pytest
import requests

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mini_rag.domain.errors import StaleIndexError  # noqa: E402
from mini_rag.domain.models import Answer, Citation, MediaRef  # noqa: E402
from mini_rag.infrastructure.inbound.http.app import create_app  # noqa: E402
from mini_rag.infrastructure.inbound.http.config import HttpConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _enable_http_logger():
    logger = logging.getLogger("mini_rag.http")
    previous = logger.disabled
    logger.disabled = False
    yield
    logger.disabled = previous


def _citation() -> Citation:
    return Citation(
        chunk_id="a1b2",
        source="doc.md",
        section="Composición",
        text="18 %.",
        score=0.9,
        page=2,
        media=(MediaRef(kind="image", mime_type="image/png", digest="abc", name="foto.png"),),
    )


class FakeAsk:
    def __init__(self):
        self.questions = []

    def __call__(self, question):
        if not question.strip():
            raise ValueError("la pregunta no puede estar vacía")
        self.questions.append(question)
        return Answer(text="Hola. 18 %. Hasta luego.", citations=(_citation(),))

    def stream(self, question):
        if not question.strip():
            raise ValueError("la pregunta no puede estar vacía")
        self.questions.append(question)
        return (_citation(),), iter(["Hola. ", "18 %. ", "Hasta luego."])


class FakeIndex:
    def __init__(self):
        self.ping_calls = 0
        self.ping_error = None

    def ping(self):
        self.ping_calls += 1
        if self.ping_error is not None:
            raise self.ping_error


class FakeRuntime:
    def __init__(self, ask=None, index=None):
        self.ask = ask or FakeAsk()
        self.index = index
        self.freshness_calls = 0
        self.stale_error = None
        self.closed = False

    def freshness(self):
        self.freshness_calls += 1
        if self.stale_error is not None:
            raise self.stale_error

    def check_ready(self):
        self.freshness()
        if self.index is not None:
            self.index.ping()

    def close(self):
        self.closed = True


class FakeVerifier:
    def __init__(self, keys=("clave-uno", "clave-dos")):
        self.keys = tuple(keys)
        self.calls = []

    def verify(self, token):
        self.calls.append(token)
        return token in self.keys


AUTH_CONFIG = HttpConfig()


@contextmanager
def _client(runtime=None, http_config=None, api_key_verifier=None):
    fake = runtime or FakeRuntime()
    config = http_config or HttpConfig(auth_enabled=False)
    with TestClient(
        create_app(
            runtime_factory=lambda: fake,
            http_config=config,
            api_key_verifier=api_key_verifier,
        )
    ) as client:
        yield client, fake


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _http_log_events(caplog) -> list[dict[str, object]]:
    events = []
    for record in caplog.records:
        if record.name != "mini_rag.http":
            continue
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if payload.get("event") == "http_request":
            events.append(payload)
    return events


def _parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        event = "message"
        data = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        events.append((event, json.loads(data)))
    return events


def test_health():
    with _client() as (client, _):
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_returns_ok_when_freshness_and_index_respond():
    index = FakeIndex()
    with _client(FakeRuntime(index=index)) as (client, fake):
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    assert fake.freshness_calls == 1
    assert index.ping_calls == 1


def test_ready_returns_unavailable_when_the_index_is_stale():
    fake = FakeRuntime()
    fake.stale_error = StaleIndexError("el índice no corresponde a los documentos configurados")
    with _client(fake) as (client, _):
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "detail": "el índice no corresponde a los documentos configurados",
    }


def test_ready_hides_internal_errors_when_ping_fails(caplog):
    index = FakeIndex()
    index.ping_error = RuntimeError("secreto-interno")
    with caplog.at_level(logging.INFO, logger="mini_rag.http"):
        with _client(FakeRuntime(index=index)) as (client, fake):
            response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "detail": "dependencia no disponible",
    }
    assert "secreto-interno" not in response.text
    assert fake.freshness_calls == 1
    assert index.ping_calls == 1
    assert any("readiness" in record.getMessage() for record in caplog.records)


def test_health_remains_live_when_the_index_is_not_ready():
    fake = FakeRuntime()
    fake.stale_error = StaleIndexError("el índice no corresponde a los documentos configurados")
    with _client(fake) as (client, _):
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 503


def test_ask_and_chat_require_authorization():
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, fake):
        for path in ("/ask", "/chat"):
            response = client.post(path, json={"question": "pregunta"})
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
            assert response.json() == {"detail": "no autorizado"}

    assert fake.freshness_calls == 0


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Basic clave-uno"}, {"Authorization": "Bearer"}]
)
def test_rejects_invalid_authorization_headers(headers):
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, _):
        response = client.post("/ask", json={"question": "pregunta"}, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "clave-uno" not in response.text


def test_rejects_an_incorrect_key():
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, _):
        response = client.post(
            "/ask",
            json={"question": "pregunta"},
            headers=_auth_headers("incorrecta"),
        )

    assert response.status_code == 401
    assert response.json() == {"detail": "no autorizado"}


@pytest.mark.parametrize("path", ["/ask", "/chat"])
def test_accepts_a_valid_bearer_key(path):
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, fake):
        response = client.post(
            path,
            json={"question": "pregunta"},
            headers=_auth_headers("clave-dos"),
        )

    assert response.status_code == 200
    assert fake.ask.questions == ["pregunta"]


def test_bearer_scheme_is_case_insensitive():
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, _):
        response = client.post(
            "/ask",
            json={"question": "pregunta"},
            headers={"Authorization": "bearer clave-uno"},
        )

    assert response.status_code == 200


def test_accepts_any_of_several_keys_for_rotation():
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, _):
        for key in ("clave-uno", "clave-dos"):
            response = client.post(
                "/ask",
                json={"question": "pregunta"},
                headers=_auth_headers(key),
            )
            assert response.status_code == 200


def test_uses_the_injected_api_key_verifier():
    verifier = FakeVerifier(["solo-esta"])
    with _client(http_config=AUTH_CONFIG, api_key_verifier=verifier) as (client, _):
        accepted = client.post(
            "/ask",
            json={"question": "pregunta"},
            headers=_auth_headers("solo-esta"),
        )
        rejected = client.post(
            "/ask",
            json={"question": "pregunta"},
            headers=_auth_headers("clave-uno"),
        )

    assert accepted.status_code == 200
    assert rejected.status_code == 401
    assert verifier.calls == ["solo-esta", "clave-uno"]


def test_health_and_ready_are_public():
    with _client(http_config=AUTH_CONFIG, api_key_verifier=FakeVerifier()) as (client, _):
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


def test_auth_disabled_allows_requests_without_a_header():
    with _client(http_config=HttpConfig(auth_enabled=False)) as (client, _):
        assert client.post("/ask", json={"question": "pregunta"}).status_code == 200


def test_auth_disabled_does_not_build_the_default_verifier(monkeypatch):
    monkeypatch.delenv("MINI_RAG_HTTP_API_KEY", raising=False)
    with _client(http_config=HttpConfig(auth_enabled=False)) as (client, _):
        assert client.post("/ask", json={"question": "pregunta"}).status_code == 200


def test_auth_enabled_fails_without_a_key(monkeypatch):
    monkeypatch.delenv("MINI_RAG_HTTP_API_KEY", raising=False)

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        create_app(runtime_factory=lambda: FakeRuntime(), http_config=HttpConfig())


def test_request_id_is_reflected_and_logged_without_sensitive_data(caplog):
    with caplog.at_level(logging.INFO, logger="mini_rag.http"):
        with _client() as (client, _):
            response = client.post(
                "/ask",
                json={"question": "pregunta secreta"},
                headers={
                    "X-Request-ID": "req-123",
                    "Authorization": "Bearer token-secreto",
                },
            )

    assert response.headers["x-request-id"] == "req-123"
    [event] = _http_log_events(caplog)
    assert event["request_id"] == "req-123"
    assert event["event"] == "http_request"
    assert event["method"] == "POST"
    assert event["path"] == "/ask"
    assert event["status"] == 200
    assert isinstance(event["duration_ms"], (int, float))
    assert event["duration_ms"] >= 0
    assert "pregunta secreta" not in caplog.text
    assert "token-secreto" not in caplog.text
    assert "Authorization" not in caplog.text


def test_request_id_is_generated_when_missing_or_invalid(caplog):
    with caplog.at_level(logging.INFO, logger="mini_rag.http"):
        with _client() as (client, _):
            first = client.get("/health")
            second = client.get("/health", headers={"X-Request-ID": "id!invalido"})

    for response in (first, second):
        assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])
    assert first.headers["x-request-id"] != second.headers["x-request-id"]
    logged_ids = [event["request_id"] for event in _http_log_events(caplog)]
    assert logged_ids == [
        first.headers["x-request-id"],
        second.headers["x-request-id"],
    ]


def test_unhandled_error_is_logged_with_status_500_and_reraises(caplog):
    class FailingAsk(FakeAsk):
        def __call__(self, question):
            raise RuntimeError("fallo inesperado")

    fake = FakeRuntime(FailingAsk())
    config = HttpConfig(auth_enabled=False)
    with caplog.at_level(logging.INFO, logger="mini_rag.http"):
        with TestClient(
            create_app(runtime_factory=lambda: fake, http_config=config),
            raise_server_exceptions=False,
        ) as client:
            response = client.post("/ask", json={"question": "pregunta"})

    assert response.status_code == 500
    [event] = _http_log_events(caplog)
    assert event["status"] == 500
    record = next(
        record
        for record in caplog.records
        if record.name == "mini_rag.http" and "http_request" in record.getMessage()
    )
    assert record.exc_info is not None


def test_ask_returns_the_answer_and_citations():
    with _client() as (client, fake):
        response = client.post("/ask", json={"question": "¿Cuánta agua tiene la miel?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Hola. 18 %. Hasta luego."
    citation = payload["citations"][0]
    assert (citation["id"], citation["source"], citation["section"]) == (
        "a1b2",
        "doc.md",
        "Composición",
    )
    assert citation["page"] == 2
    assert citation["media"] == [
        {"kind": "image", "mime_type": "image/png", "digest": "abc", "name": "foto.png"}
    ]
    assert citation["score"] == 0.9
    assert fake.ask.questions == ["¿Cuánta agua tiene la miel?"]
    assert fake.freshness_calls == 1


def test_ask_rejects_an_empty_question():
    with _client() as (client, fake):
        response = client.post("/ask", json={"question": ""})

    assert response.status_code == 422
    assert fake.freshness_calls == 0


def test_ask_rejects_a_blank_question():
    with _client() as (client, fake):
        response = client.post("/ask", json={"question": "   "})

    assert response.status_code == 400
    assert response.json() == {"detail": "la pregunta no puede estar vacía"}
    assert fake.freshness_calls == 0


def test_ask_returns_conflict_when_the_index_is_stale():
    fake = FakeRuntime()
    fake.stale_error = StaleIndexError("el índice no corresponde a los documentos configurados")
    with _client(fake) as (client, _):
        response = client.post("/ask", json={"question": "¿Cuánta agua tiene la miel?"})

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail.startswith("el índice no corresponde")
    assert "mini-rag-ingest" in detail
    assert fake.ask.questions == []


def test_chat_returns_conflict_as_json_before_the_stream():
    fake = FakeRuntime()
    fake.stale_error = StaleIndexError("el índice no corresponde a los documentos configurados")
    with _client(fake) as (client, _):
        response = client.post("/chat", json={"question": "¿Cuánta agua tiene la miel?"})

    assert response.status_code == 409
    assert response.headers["content-type"].startswith("application/json")
    assert "mini-rag-ingest" in response.json()["detail"]
    assert "event:" not in response.text
    assert fake.ask.questions == []


def test_runtime_is_built_once_and_closed_on_shutdown():
    builds = 0
    runtime = FakeRuntime()

    def factory():
        nonlocal builds
        builds += 1
        return runtime

    with TestClient(
        create_app(runtime_factory=factory, http_config=HttpConfig(auth_enabled=False))
    ) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/ask", json={"question": "uno"}).status_code == 200
        assert client.post("/ask", json={"question": "dos"}).status_code == 200
        assert builds == 1
        assert runtime.closed is False

    assert runtime.closed is True


def test_startup_fails_when_the_runtime_cannot_be_built():
    def factory():
        raise ValueError("MINI_RAG_API_KEY no está definida")

    with pytest.raises(ValueError, match="MINI_RAG_API_KEY"):
        with TestClient(
            create_app(runtime_factory=factory, http_config=HttpConfig(auth_enabled=False))
        ):
            pass


def test_chat_streams_citations_tokens_and_done():
    with _client() as (client, fake):
        response = client.post("/chat", json={"question": "¿Cuánta agua tiene la miel?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    assert events[0][0] == "citations"
    assert events[0][1][0]["section"] == "Composición"
    assert [data["text"] for event, data in events if event == "token"] == [
        "Hola. ",
        "18 %. ",
        "Hasta luego.",
    ]
    assert events[-1][0] == "done"
    assert fake.ask.questions == ["¿Cuánta agua tiene la miel?"]
    assert fake.freshness_calls == 1


def test_chat_reports_an_error_after_starting():
    class FailingAsk(FakeAsk):
        def stream(self, question):
            def tokens():
                yield "Hola"
                raise RuntimeError("fallo del modelo")

            return (), tokens()

    with _client(FakeRuntime(FailingAsk())) as (client, _):
        response = client.post("/chat", json={"question": "pregunta"})

    events = _parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "fallo del modelo" in events[-1][1]["detail"]


def test_chat_rejects_an_empty_question():
    with _client() as (client, fake):
        response = client.post("/chat", json={"question": ""})

    assert response.status_code == 422
    assert fake.freshness_calls == 0


def test_chat_rejects_a_blank_question():
    with _client() as (client, fake):
        response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 400
    assert response.json() == {"detail": "la pregunta no puede estar vacía"}
    assert fake.freshness_calls == 0


class ProviderErrorAsk(FakeAsk):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def __call__(self, question):
        raise self.error

    def stream(self, question):
        raise self.error


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (
            requests.Timeout("secreto-del-proveedor"),
            504,
            "tiempo de espera agotado del proveedor",
        ),
        (
            requests.ConnectionError("secreto-del-proveedor"),
            502,
            "fallo del proveedor",
        ),
    ],
)
def test_ask_maps_provider_errors(error, status_code, detail):
    fake = FakeRuntime(ProviderErrorAsk(error))
    with _client(fake) as (client, _):
        response = client.post("/ask", json={"question": "pregunta"})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}
    assert "secreto-del-proveedor" not in response.text


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (
            requests.Timeout("secreto-del-proveedor"),
            504,
            "tiempo de espera agotado del proveedor",
        ),
        (
            requests.ConnectionError("secreto-del-proveedor"),
            502,
            "fallo del proveedor",
        ),
    ],
)
def test_chat_maps_provider_errors_before_starting_the_stream(error, status_code, detail):
    fake = FakeRuntime(ProviderErrorAsk(error))
    with _client(fake) as (client, _):
        response = client.post("/chat", json={"question": "pregunta"})

    assert response.status_code == status_code
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"detail": detail}
    assert "secreto-del-proveedor" not in response.text
    assert "event:" not in response.text
