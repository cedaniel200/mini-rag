import pytest
import requests

from mini_rag.infrastructure.outbound.providers.anthropic import (
    DEFAULT_ANTHROPIC_VERSION,
    AnthropicChatClient,
)
from mini_rag.infrastructure.outbound.providers.config import ChatConfig
from mini_rag.infrastructure.outbound.providers.registry import get_chat_profile

BASE_URL = "https://api.anthropic.com/v1"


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


class FakeSession:
    def __init__(self, payload=None, lines=None, status_code=200, text=""):
        self.payload = payload
        self.lines = lines or []
        self.status_code = status_code
        self.text = text
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, stream=False):
        self.calls.append({"url": url, "json": json, "headers": headers, "stream": stream})
        if stream:
            return FakeStreamResponse(self.lines, self.status_code, self.text)
        return FakeResponse(self.payload, self.status_code, self.text)


class SequenceSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, stream=False):
        self.calls.append(
            {"url": url, "json": json, "headers": headers, "stream": stream, "timeout": timeout}
        )
        if len(self._responses) > 1:
            step = self._responses.pop(0)
        else:
            step = self._responses[0]
        if isinstance(step, Exception):
            raise step
        return step


def _client(session) -> AnthropicChatClient:
    return AnthropicChatClient("key", "claude-test", BASE_URL, session=session)


def test_complete_sends_the_native_payload_and_joins_text_blocks():
    session = FakeSession(
        payload={
            "content": [
                {"type": "text", "text": "  Hola. "},
                {"type": "tool_use", "id": "tool-1"},
                {"type": "text", "text": "Hasta luego.  "},
            ]
        }
    )

    text = _client(session).complete("prompt")

    assert text == "Hola. Hasta luego."
    call = session.calls[0]
    assert call["url"] == f"{BASE_URL}/messages"
    assert call["headers"] == {
        "Authorization": "Bearer key",
        "anthropic-version": DEFAULT_ANTHROPIC_VERSION,
    }
    assert call["json"] == {
        "model": "claude-test",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "prompt"}],
    }
    assert call["stream"] is False


def test_complete_rejects_a_response_without_text():
    session = FakeSession(payload={"content": [{"type": "tool_use", "id": "t"}]})

    with pytest.raises(ValueError, match="texto"):
        _client(session).complete("prompt")


def test_complete_includes_the_response_body_when_the_api_fails():
    session = FakeSession(payload={}, status_code=400, text='{"error": "bad"}')

    with pytest.raises(requests.HTTPError) as error:
        _client(session).complete("prompt")

    assert "bad" in str(error.value)


def test_stream_emits_text_delta_events():
    lines = [
        "event: message_start",
        'data: {"type": "message_start"}',
        "",
        "event: content_block_delta",
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hola"}}',
        "",
        "event: ping",
        'data: {"type": "ping"}',
        "event: content_block_delta",
        (
            'data: {"type": "content_block_delta", "delta": '
            '{"type": "input_json_delta", "partial_json": "{}"}}'
        ),
        "event: content_block_delta",
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " mundo"}}',
        "event: message_stop",
        'data: {"type": "message_stop"}',
    ]
    session = FakeSession(lines=lines)

    chunks = list(_client(session).stream("prompt"))

    assert chunks == ["Hola", " mundo"]
    call = session.calls[0]
    assert call["url"] == f"{BASE_URL}/messages"
    assert call["headers"]["anthropic-version"] == DEFAULT_ANTHROPIC_VERSION
    assert call["json"]["stream"] is True
    assert call["stream"] is True


def test_stream_raises_on_an_error_event():
    lines = ['data: {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}']
    session = FakeSession(lines=lines)

    with pytest.raises(ValueError, match="Anthropic"):
        list(_client(session).stream("prompt"))


def test_stream_includes_the_response_body_when_the_api_fails():
    session = FakeSession(lines=[], status_code=401, text='{"error": "unauthorized"}')

    with pytest.raises(requests.HTTPError) as error:
        list(_client(session).stream("prompt"))

    assert "unauthorized" in str(error.value)


def test_rejects_an_empty_api_key():
    with pytest.raises(ValueError):
        AnthropicChatClient("   ", "claude-test", BASE_URL)


def test_complete_retries_429_then_succeeds():
    session = SequenceSession(
        [
            FakeResponse({}, status_code=429, text='{"error": "busy"}'),
            FakeResponse({"content": [{"type": "text", "text": "Hola"}]}),
        ]
    )
    sleeps = []
    client = AnthropicChatClient(
        "key",
        "claude-test",
        BASE_URL,
        session=session,
        max_retries=1,
        backoff=0.2,
        sleep=sleeps.append,
    )

    assert client.complete("prompt") == "Hola"
    assert len(session.calls) == 2
    assert len(sleeps) == 1


def test_complete_does_not_retry_400():
    session = SequenceSession([FakeResponse({}, status_code=400, text='{"error": "bad"}')])
    sleeps = []
    client = AnthropicChatClient(
        "key",
        "claude-test",
        BASE_URL,
        session=session,
        max_retries=2,
        backoff=0.2,
        sleep=sleeps.append,
    )

    with pytest.raises(requests.HTTPError) as error:
        client.complete("prompt")

    assert len(session.calls) == 1
    assert sleeps == []
    assert "bad" in str(error.value)


def test_stream_retries_opening_before_the_first_token():
    lines = [
        ('data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hola"}}'),
        'data: {"type": "message_stop"}',
    ]
    session = SequenceSession(
        [
            FakeStreamResponse([], status_code=503, text="overloaded"),
            FakeStreamResponse(lines),
        ]
    )
    sleeps = []
    client = AnthropicChatClient(
        "key",
        "claude-test",
        BASE_URL,
        session=session,
        max_retries=1,
        backoff=0.2,
        sleep=sleeps.append,
    )

    assert list(client.stream("prompt")) == ["Hola"]
    assert len(session.calls) == 2
    assert all(call["stream"] is True for call in session.calls)
    assert len(sleeps) == 1


def test_from_config_reads_the_profile_version():
    config = ChatConfig(
        provider=get_chat_profile("anthropic"),
        api_key="key",
        base_url=BASE_URL,
        model="claude-test",
        temperature=1.0,
        top_p=0.95,
    )

    client = AnthropicChatClient.from_config(config)

    assert client._anthropic_version == "2026-10-21"


def test_from_config_propagates_retry_settings():
    from mini_rag.infrastructure.outbound.providers.config import RetryConfig

    config = ChatConfig(
        provider=get_chat_profile("anthropic"),
        api_key="key",
        base_url=BASE_URL,
        model="claude-test",
        temperature=1.0,
        top_p=0.95,
        retry=RetryConfig(timeout=5.0, max_retries=4, backoff=1.5),
    )

    client = AnthropicChatClient.from_config(config)

    assert (client._timeout, client._max_retries, client._backoff) == (5.0, 4, 1.5)
