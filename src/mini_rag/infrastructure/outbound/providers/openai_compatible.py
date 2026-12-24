"""Clientes para APIs compatibles con la de OpenAI.

Uno por puerto: ``OpenAIChatClient`` implementa ``LanguageModel`` y
``OpenAIEmbeddingClient`` implementa ``Embedder``. Lo específico de cada
proveedor (URL base y campos extra del payload) viene del perfil, no de aquí.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence

import requests

from mini_rag.domain.models import EmbeddingInput
from mini_rag.infrastructure.outbound.providers.config import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_PROVIDER_BACKOFF,
    DEFAULT_PROVIDER_MAX_RETRIES,
    DEFAULT_PROVIDER_TIMEOUT,
    ChatConfig,
    EmbeddingConfig,
)
from mini_rag.infrastructure.outbound.providers.http import post_with_retries


class _OpenAICompatibleHttp:
    """Lo común: URL base, clave, sesión y manejo de errores."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_PROVIDER_TIMEOUT,
        max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
        backoff: float = DEFAULT_PROVIDER_BACKOFF,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise ValueError("la clave de API no puede estar vacía")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = session or requests.Session()
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep

    def _post(self, path: str, payload: dict) -> dict:
        response = self._post_raw(path, payload)
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise requests.HTTPError(f"{error} — {response.text}", response=response) from error
        return response.json()

    def _post_raw(
        self,
        path: str,
        payload: dict,
        *,
        stream: bool = False,
    ) -> requests.Response:
        return post_with_retries(
            self._session,
            f"{self._base_url}{path}",
            payload=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout,
            max_retries=self._max_retries,
            backoff=self._backoff,
            sleep=self._sleep,
            stream=stream,
        )


class OpenAIChatClient(_OpenAICompatibleHttp):
    """Genera respuestas con /chat/completions."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        extra: Mapping[str, object] | None = None,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_PROVIDER_TIMEOUT,
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
        backoff: float = DEFAULT_PROVIDER_BACKOFF,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            api_key,
            base_url,
            session=session,
            timeout=timeout,
            max_retries=max_retries,
            backoff=backoff,
            sleep=sleep,
        )
        self._model = model
        self._extra = dict(extra or {})
        self._temperature = temperature
        self._top_p = top_p

    @classmethod
    def from_config(cls, config: ChatConfig) -> OpenAIChatClient:
        """Construye el cliente de chat a partir de su configuración."""
        return cls(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url,
            extra=config.provider.extra,
            temperature=config.temperature,
            top_p=config.top_p,
            timeout=config.retry.timeout,
            max_retries=config.retry.max_retries,
            backoff=config.retry.backoff,
        )

    def complete(self, prompt: str) -> str:
        """Devuelve el mensaje del asistente para el prompt."""
        data = self._post("/chat/completions", self._payload(prompt))
        return data["choices"][0]["message"]["content"].strip()

    def stream(self, prompt: str) -> Iterator[str]:
        """Devuelve la respuesta en el orden en que llega (SSE del proveedor)."""
        payload = self._payload(prompt, stream=True)
        response = self._post_raw("/chat/completions", payload, stream=True)
        with response:
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                raise requests.HTTPError(f"{error} — {response.text}", response=response) from error
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content

    def _payload(self, prompt: str, *, stream: bool = False) -> dict:
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_tokens": 512,
            **self._extra,
        }
        if stream:
            payload["stream"] = True
        return payload


class OpenAIEmbeddingClient(_OpenAICompatibleHttp):
    """Vectoriza textos con /embeddings."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        extra: Mapping[str, object] | None = None,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_PROVIDER_TIMEOUT,
        max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
        backoff: float = DEFAULT_PROVIDER_BACKOFF,
        sleep: Callable[[float], None] = time.sleep,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size debe ser mayor o igual a 1")
        super().__init__(
            api_key,
            base_url,
            session=session,
            timeout=timeout,
            max_retries=max_retries,
            backoff=backoff,
            sleep=sleep,
        )
        self._model = model
        self._extra = dict(extra or {})
        self._batch_size = batch_size

    @classmethod
    def from_config(cls, config: EmbeddingConfig) -> OpenAIEmbeddingClient:
        """Construye el cliente de embeddings a partir de su configuración."""
        return cls(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url,
            extra=config.provider.extra,
            timeout=config.retry.timeout,
            max_retries=config.retry.max_retries,
            backoff=config.retry.backoff,
            batch_size=config.batch_size,
        )

    def embed_documents(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Devuelve un vector por fragmento, con el rol de documento."""
        texts = [_text_of(item) for item in inputs]
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_texts(batch, input_type="passage"))
        return vectors

    def embed_query(self, input: EmbeddingInput) -> list[float]:
        """Devuelve el vector de la consulta, con el rol de consulta."""
        return self._embed_texts([_text_of(input)], input_type="query")[0]

    def _embed_texts(self, texts: list[str], input_type: str) -> list[list[float]]:
        payload = {
            "model": self._model,
            "input": texts,
            **self._extra,
        }
        if "input_type" in payload:
            payload["input_type"] = input_type
        data = self._post("/embeddings", payload)
        return [item["embedding"] for item in data["data"]]


def _text_of(input: EmbeddingInput) -> str:
    """El adaptador compatible con OpenAI actual solo vectoriza texto."""
    if input.media:
        kinds = ", ".join(sorted({media.kind for media in input.media}))
        raise ValueError(f"el adaptador de embeddings solo vectoriza texto; no admite {kinds}")
    return input.text
