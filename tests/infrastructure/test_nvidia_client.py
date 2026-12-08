import pytest

from mini_rag.infrastructure.nvidia.client import NvidiaClient


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return FakeResponse(self.payload)


def test_embed_returns_one_vector_per_text():
    session = FakeSession({"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]})
    client = NvidiaClient("key", "chat", "embed", session=session)

    vectors = client.embed(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert session.calls[0]["json"]["input"] == ["a", "b"]
    assert session.calls[0]["json"]["input_type"] == "query"
    assert session.calls[0]["json"]["modality"] == "text"
    assert session.calls[0]["json"]["encoding_format"] == "float"
    assert session.calls[0]["json"]["truncate"] == "END"


def test_complete_returns_the_message_without_spaces():
    session = FakeSession({"choices": [{"message": {"content": "  hola  "}}]})
    client = NvidiaClient("key", "chat", "embed", session=session)

    assert client.complete("prompt") == "hola"


def test_complete_sends_the_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})
    client = NvidiaClient("key", "chat", "embed", session=session)

    client.complete("prompt")

    payload = session.calls[0]["json"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_complete_accepts_other_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})
    client = NvidiaClient(
        "key",
        "chat",
        "embed",
        session=session,
        temperature=0.2,
        top_p=0.8,
        enable_thinking=True,
    )

    client.complete("prompt")

    payload = session.calls[0]["json"]
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.8
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}


def test_rejects_an_empty_api_key():
    with pytest.raises(ValueError):
        NvidiaClient("   ", "chat", "embed")
