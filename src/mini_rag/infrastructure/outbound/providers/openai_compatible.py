"""Clientes para APIs compatibles con la de OpenAI.

Uno por puerto: ``OpenAIChatClient`` implementa ``LanguageModel`` y
``OpenAIEmbeddingClient`` implementa ``Embedder``. Lo específico de cada
proveedor (URL base y campos extra del payload) viene del perfil, no de aquí.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence

import requests

from mini_rag.domain.models import EmbeddingInput
from mini_rag.infrastructure.outbound.providers.config import ChatConfig, EmbeddingConfig


class _OpenAICompatibleHttp:
    """Lo común: URL base, clave, sesión y manejo de errores."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        session: requests.Session | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("la clave de API no puede estar vacía")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = session or requests.Session()
        self._timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        response = self._session.post(
            f"{self._base_url}{path}",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise requests.HTTPError(f"{error} — {response.text}", response=response) from error
        return response.json()


class OpenAIChatClient(_OpenAICompatibleHttp):
    """Genera respuestas con /chat/completions."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        extra: Mapping[str, object] | None = None,
        session: requests.Session | None = None,
        timeout: float = 60.0,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> None:
        super().__init__(api_key, base_url, session=session, timeout=timeout)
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
        )

    def complete(self, prompt: str) -> str:
        """Devuelve el mensaje del asistente para el prompt."""
        data = self._post("/chat/completions", self._payload(prompt))
        return data["choices"][0]["message"]["content"].strip()

    def stream(self, prompt: str) -> Iterator[str]:
        """Devuelve la respuesta en el orden en que llega (SSE del proveedor)."""
        payload = self._payload(prompt, stream=True)
        with self._session.post(
            f"{self._base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout,
            stream=True,
        ) as response:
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
        timeout: float = 60.0,
    ) -> None:
        super().__init__(api_key, base_url, session=session, timeout=timeout)
        self._model = model
        self._extra = dict(extra or {})

    @classmethod
    def from_config(cls, config: EmbeddingConfig) -> OpenAIEmbeddingClient:
        """Construye el cliente de embeddings a partir de su configuración."""
        return cls(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url,
            extra=config.provider.extra,
        )

    def embed_documents(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Devuelve un vector por fragmento, con el rol de documento."""
        return self._embed(inputs, input_type="passage")

    def embed_query(self, input: EmbeddingInput) -> list[float]:
        """Devuelve el vector de la consulta, con el rol de consulta."""
        return self._embed([input], input_type="query")[0]

    def _embed(self, inputs: Sequence[EmbeddingInput], input_type: str) -> list[list[float]]:
        texts = [_text_of(item) for item in inputs]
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
