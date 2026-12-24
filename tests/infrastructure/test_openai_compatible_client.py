import pytest
import requests

from mini_rag.domain.models import ContentPart, EmbeddingInput, MediaRef
from mini_rag.infrastructure.outbound.providers.openai_compatible import (
    OpenAIChatClient,
    OpenAIEmbeddingClient,
)
from mini_rag.infrastructure.outbound.providers.registry import (
    get_chat_profile,
    get_embedding_profile,
)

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


def _chat(session, **kwargs):
    return OpenAIChatClient(
        "key",
        "chat",
        BASE_URL,
        extra=get_chat_profile("nvidia").extra,
        session=session,
        **kwargs,
    )


def _embeddings(session, extra=None):
    return OpenAIEmbeddingClient(
        "key",
        "embed",
        BASE_URL,
        extra=get_embedding_profile("nvidia").extra if extra is None else extra,
        session=session,
    )


# --- Chat ---------------------------------------------------------------


def test_complete_returns_the_message_without_spaces():
    session = FakeSession({"choices": [{"message": {"content": "  hola  "}}]})

    assert _chat(session).complete("prompt") == "hola"


def test_complete_sends_the_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})

    _chat(session).complete("prompt")

    assert session.calls[0]["url"] == f"{BASE_URL}/chat/completions"
    assert session.calls[0]["headers"] == {"Authorization": "Bearer key"}
    payload = session.calls[0]["json"]
    assert payload["model"] == "chat"
    assert payload["messages"] == [{"role": "user", "content": "prompt"}]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_complete_accepts_other_generation_settings():
    session = FakeSession({"choices": [{"message": {"content": "hola"}}]})
    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    client = OpenAIChatClient(
        "key", "chat", BASE_URL, extra=extra, session=session, temperature=0.2, top_p=0.8
    )

    client.complete("prompt")

    payload = session.calls[0]["json"]
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.8
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}


def test_includes_the_response_body_when_the_api_fails():
    session = FakeSession({}, status_code=404, text='{"detail": "model not found"}')

    with pytest.raises(requests.HTTPError) as error:
        _chat(session).complete("prompt")

    assert "model not found" in str(error.value)


def test_chat_rejects_an_empty_api_key():
    with pytest.raises(ValueError):
        OpenAIChatClient("   ", "chat", BASE_URL)


# --- Embeddings ---------------------------------------------------------


def _inputs(*texts: str) -> list[EmbeddingInput]:
    return [EmbeddingInput.from_text(text) for text in texts]


def test_embed_documents_returns_one_vector_per_text():
    session = FakeSession({"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]})

    vectors = _embeddings(session).embed_documents(_inputs("a", "b"))

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert session.calls[0]["url"] == f"{BASE_URL}/embeddings"
    assert session.calls[0]["headers"] == {"Authorization": "Bearer key"}
    payload = session.calls[0]["json"]
    assert payload["model"] == "embed"
    assert payload["input"] == ["a", "b"]
    assert payload["input_type"] == "passage"
    assert payload["modality"] == "text"
    assert payload["encoding_format"] == "float"
    assert payload["truncate"] == "END"


def test_embed_query_uses_the_query_role():
    session = FakeSession({"data": [{"embedding": [0.1, 0.2]}]})

    vector = _embeddings(session).embed_query(EmbeddingInput.from_text("a"))

    assert vector == [0.1, 0.2]
    assert session.calls[0]["json"]["input"] == ["a"]
    assert session.calls[0]["json"]["input_type"] == "query"


def test_embed_query_only_sends_input_type_when_the_profile_declares_it():
    session = FakeSession({"data": [{"embedding": [0.1]}]})

    _embeddings(session, extra={"encoding_format": "float"}).embed_query(
        EmbeddingInput.from_text("a")
    )

    assert "input_type" not in session.calls[0]["json"]
    assert session.calls[0]["json"]["encoding_format"] == "float"


def test_embeddings_reject_media_inputs():
    media = MediaRef(kind="image", mime_type="image/png", digest="abc")
    input = EmbeddingInput(parts=(ContentPart.from_media(media),))
    session = FakeSession({"data": []})

    with pytest.raises(ValueError, match="texto"):
        _embeddings(session).embed_query(input)


def test_includes_the_response_body_when_the_embedding_api_fails():
    session = FakeSession({}, status_code=400, text='{"detail": "bad request"}')

    with pytest.raises(requests.HTTPError) as error:
        _embeddings(session).embed_documents(_inputs("a"))

    assert "bad request" in str(error.value)


def test_embeddings_reject_an_empty_api_key():
    with pytest.raises(ValueError):
        OpenAIEmbeddingClient("   ", "embed", BASE_URL)


class FakeStreamResponse(FakeResponse):
    def __init__(self, lines, status_code=200, text=""):
        super().__init__({}, status_code, text)
        self._lines = lines

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeStreamSession(FakeSession):
    def __init__(self, lines, status_code=200, text=""):
        super().__init__({}, status_code, text)
        self._lines = lines

    def post(self, url, json=None, headers=None, timeout=None, stream=False):
        self.calls.append({"url": url, "json": json, "headers": headers, "stream": stream})
        return FakeStreamResponse(self._lines, self.status_code, self.text)


def test_stream_yields_the_delta_content():
    lines = [
        'data: {"choices": [{"delta": {"content": "Hola"}}]}',
        "",
        'data: {"choices": [{"delta": {"content": " mundo"}}]}',
        "data: [DONE]",
    ]
    session = FakeStreamSession(lines)

    chunks = list(_chat(session).stream("prompt"))

    assert chunks == ["Hola", " mundo"]
    assert session.calls[0]["stream"] is True
    assert session.calls[0]["json"]["stream"] is True
    assert session.calls[0]["url"] == f"{BASE_URL}/chat/completions"


def test_stream_ignores_chunks_without_content():
    lines = [
        'data: {"choices": [{"delta": {"role": "assistant"}}]}',
        'data: {"choices": [{"delta": {"content": "Hola"}}]}',
        "data: [DONE]",
    ]
    session = FakeStreamSession(lines)

    assert list(_chat(session).stream("prompt")) == ["Hola"]


def test_stream_includes_the_response_body_when_the_api_fails():
    session = FakeStreamSession([], status_code=400, text='{"detail": "bad request"}')

    with pytest.raises(requests.HTTPError) as error:
        list(_chat(session).stream("prompt"))

    assert "bad request" in str(error.value)
