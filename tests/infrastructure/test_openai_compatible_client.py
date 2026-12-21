import pytest
import requests

from mini_rag.infrastructure.providers.client import OpenAICompatibleClient
from mini_rag.infrastructure.providers.profile import NVIDIA

BASE_URL = "https://api.example/v1"


class FakeResponse:
    def __init__(self, payload, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload, status_code=200, text=""):
        self.payload = payload
        self.status_code = status_code
        self.text = text
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return FakeResponse(self.payload, self.status_code, self.text)


def _client(session, **kwargs):
    return OpenAICompatibleClient(
        "key",
        "chat",
        "embed",
        BASE_URL,
        chat_extra=NVIDIA.chat_extra,
        embedding_extra=NVIDIA.embedding_extra,
        session=session,
        **kwargs,
    )


def test_embed_returns_one_vector_per_text():
    session = FakeSession({"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]})

    vectors = _client(session).embed(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert session.calls[0]["url"] == f"{BASE_URL}/embeddings"
    payload = session.calls[0]["json"]
    assert payload["input"] == ["a", "b"]
    assert payload["input_type"] == "query"
    assert payload["modality"] == "text"
    assert payload["encoding_format"] == "float"
    assert payload["truncate"] == "END"
    assert session.calls[0]["headers"] == {"Authorization": "Bearer key"}


def test_embed_uses_the_requested_input_type():
    session = FakeSession({"data": [{"embedding": [0.1]}]})

    _client(session).embed(["a"], input_type="passage")

    assert session.calls[0]["json"]["input_type"] == "passage"


def test_embed_only_sends_input_type_when_the_profile_declares_it():
    session = FakeSession({"data": [{"embedding": [0.1]}]})
    client = OpenAICompatibleClient("key", "chat", "embed", BASE_URL, session=session)

    client.embed(["a"])

    assert "input_type" not in session.calls[0]["json"]


def test_complete_returns_the_message_without_spaces():
    session = FakeSession({"choices": [{"message": {"content": "  hola  "}}]})

    assert _client(session).complete("prompt") == "hola"


def test_complete_sends_the_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})

    _client(session).complete("prompt")

    payload = session.calls[0]["json"]
    assert payload["model"] == "chat"
    assert payload["messages"] == [{"role": "user", "content": "prompt"}]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_complete_accepts_other_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})
    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    client = OpenAICompatibleClient(
        "key",
        "chat",
        "embed",
        BASE_URL,
        chat_extra=extra,
        session=session,
        temperature=0.2,
        top_p=0.8,
    )

    client.complete("prompt")

    payload = session.calls[0]["json"]
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.8
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}


def test_includes_the_response_body_when_the_api_fails():
    session = FakeSession({}, status_code=404, text='{"detail": "model not found"}')

    with pytest.raises(requests.HTTPError) as error:
        _client(session).embed(["a"])

    assert "model not found" in str(error.value)


def test_rejects_an_empty_api_key():
    with pytest.raises(ValueError):
        OpenAICompatibleClient("   ", "chat", "embed", BASE_URL)
