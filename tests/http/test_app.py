import json
from contextlib import contextmanager

import pytest
import requests

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mini_rag.domain.errors import StaleIndexError  # noqa: E402
from mini_rag.domain.models import Answer, Citation, MediaRef  # noqa: E402
from mini_rag.infrastructure.inbound.http.app import create_app  # noqa: E402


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


class FakeRuntime:
    def __init__(self, ask=None):
        self.ask = ask or FakeAsk()
        self.freshness_calls = 0
        self.stale_error = None
        self.closed = False

    def freshness(self):
        self.freshness_calls += 1
        if self.stale_error is not None:
            raise self.stale_error

    def close(self):
        self.closed = True


@contextmanager
def _client(runtime=None):
    fake = runtime or FakeRuntime()
    with TestClient(create_app(runtime_factory=lambda: fake)) as client:
        yield client, fake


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

    with TestClient(create_app(runtime_factory=factory)) as client:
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
        with TestClient(create_app(runtime_factory=factory)):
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
