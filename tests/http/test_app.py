import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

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


def _client(ask=None) -> tuple[TestClient, FakeAsk]:
    fake = ask or FakeAsk()
    return TestClient(create_app(ask_factory=lambda: fake)), fake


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
    client, _ = _client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_the_answer_and_citations():
    client, fake = _client()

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
    assert fake.questions == ["¿Cuánta agua tiene la miel?"]


def test_ask_rejects_an_empty_question():
    client, _ = _client()

    response = client.post("/ask", json={"question": ""})

    assert response.status_code == 422


def test_ask_rejects_a_blank_question():
    client, _ = _client()

    response = client.post("/ask", json={"question": "   "})

    assert response.status_code == 400


def test_chat_streams_citations_tokens_and_done():
    client, _ = _client()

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


def test_chat_reports_an_error_after_starting():
    class FailingAsk(FakeAsk):
        def stream(self, question):
            def tokens():
                yield "Hola"
                raise RuntimeError("fallo del modelo")

            return (), tokens()

    client, _ = _client(FailingAsk())

    response = client.post("/chat", json={"question": "pregunta"})

    events = _parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "fallo del modelo" in events[-1][1]["detail"]


def test_chat_rejects_an_empty_question():
    client, _ = _client()

    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 422
