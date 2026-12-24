"""Proveedor Anthropic: chat nativo con /v1/messages (no ofrece embeddings).

La API de Anthropic no es compatible con OpenAI: usa otro endpoint, otras
cabeceras y otra forma de respuesta. El perfil declara su versión de API.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator

import requests

from mini_rag.domain.ports import LanguageModel
from mini_rag.infrastructure.outbound.providers.config import (
    DEFAULT_PROVIDER_BACKOFF,
    DEFAULT_PROVIDER_MAX_RETRIES,
    DEFAULT_PROVIDER_TIMEOUT,
    ChatConfig,
    ProviderProfile,
)
from mini_rag.infrastructure.outbound.providers.http import post_with_retries

DEFAULT_ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_MAX_TOKENS = 512

CHAT_PROFILE = ProviderProfile(
    name="anthropic",
    base_url="https://api.anthropic.com/v1",
    default_model="claude-sonnet-5-5",
    extra={"anthropic_version": DEFAULT_ANTHROPIC_VERSION},
)


class AnthropicChatClient:
    """``LanguageModel`` sobre la Messages API nativa de Anthropic."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_PROVIDER_TIMEOUT,
        max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
        backoff: float = DEFAULT_PROVIDER_BACKOFF,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise ValueError("la clave de API no puede estar vacía")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version
        self._max_tokens = max_tokens
        self._session = session or requests.Session()
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep

    @classmethod
    def from_config(cls, config: ChatConfig) -> AnthropicChatClient:
        """Construye el cliente nativo a partir de la configuración de chat."""
        return cls(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url,
            anthropic_version=str(
                config.provider.extra.get("anthropic_version", DEFAULT_ANTHROPIC_VERSION)
            ),
            timeout=config.retry.timeout,
            max_retries=config.retry.max_retries,
            backoff=config.retry.backoff,
        )

    def complete(self, prompt: str) -> str:
        """Devuelve el texto agregado de los bloques ``text`` de la respuesta."""
        data = self._post(self._payload(prompt))
        return _text_from_content(data.get("content"))

    def stream(self, prompt: str) -> Iterator[str]:
        """Emite los ``text_delta`` del stream SSE nativo de Anthropic."""
        payload = self._payload(prompt, stream=True)
        response = self._post_raw(payload, stream=True)
        with response:
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                raise requests.HTTPError(f"{error} — {response.text}", response=response) from error
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line.removeprefix("data:").strip())
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "content_block_delta":
                    delta = event.get("delta") or {}
                    if isinstance(delta, dict) and delta.get("type") == "text_delta":
                        text = delta.get("text")
                        if text:
                            yield text
                elif kind == "error":
                    raise ValueError(f"error de Anthropic: {event.get('error')}")
                elif kind == "message_stop":
                    break

    def _payload(self, prompt: str, *, stream: bool = False) -> dict:
        # Anthropic 5.x ya no acepta temperature/top_p; el perfil usa sus defaults.
        payload = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if stream:
            payload["stream"] = True
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "anthropic-version": self._anthropic_version,
        }

    def _post(self, payload: dict) -> dict:
        response = self._post_raw(payload)
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise requests.HTTPError(f"{error} — {response.text}", response=response) from error
        return response.json()

    def _post_raw(self, payload: dict, *, stream: bool = False) -> requests.Response:
        return post_with_retries(
            self._session,
            f"{self._base_url}/messages",
            payload=payload,
            headers=self._headers(),
            timeout=self._timeout,
            max_retries=self._max_retries,
            backoff=self._backoff,
            sleep=self._sleep,
            stream=stream,
        )


def _text_from_content(content: object) -> str:
    if not isinstance(content, list):
        raise ValueError("la respuesta de Anthropic no tiene bloques de contenido")
    text = "".join(
        str(block.get("text", ""))
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    if not text:
        raise ValueError("la respuesta de Anthropic no contiene texto")
    return text


def build_chat(config: ChatConfig) -> LanguageModel:
    return AnthropicChatClient.from_config(config)
