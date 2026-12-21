"""Cliente para APIs compatibles con la de OpenAI.

El mismo cliente cubre los dos puertos: ``Embedder`` para la recuperación y
``LanguageModel`` para la respuesta. Los caprichos de cada proveedor (URL base
y campos extra del payload) vienen del perfil, no de este archivo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import requests

from mini_rag.infrastructure.providers.config import ClientConfig


class OpenAICompatibleClient:
    """Envoltorio pequeño sobre /embeddings y /chat/completions."""

    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        base_url: str,
        chat_extra: Mapping[str, object] | None = None,
        embedding_extra: Mapping[str, object] | None = None,
        session: requests.Session | None = None,
        timeout: float = 60.0,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> None:
        if not api_key.strip():
            raise ValueError("la clave de API no puede estar vacía")
        self._api_key = api_key
        self._chat_model = chat_model
        self._embedding_model = embedding_model
        self._base_url = base_url.rstrip("/")
        self._chat_extra = dict(chat_extra or {})
        self._embedding_extra = dict(embedding_extra or {})
        self._session = session or requests.Session()
        self._timeout = timeout
        self._temperature = temperature
        self._top_p = top_p

    @classmethod
    def from_config(cls, config: ClientConfig) -> OpenAICompatibleClient:
        """Construye el cliente a partir de la configuración y su perfil."""
        return cls(
            api_key=config.api_key,
            chat_model=config.chat_model,
            embedding_model=config.embedding_model,
            base_url=config.base_url,
            chat_extra=config.provider.chat_extra,
            embedding_extra=config.provider.embedding_extra,
            temperature=config.temperature,
            top_p=config.top_p,
        )

    def embed(self, texts: Sequence[str], input_type: str = "query") -> list[list[float]]:
        """Devuelve un vector por texto. Usa ``passage`` al indexar fragmentos."""
        payload = {
            "model": self._embedding_model,
            "input": list(texts),
            **self._embedding_extra,
        }
        if "input_type" in payload:
            payload["input_type"] = input_type
        data = self._post("/embeddings", payload)
        return [item["embedding"] for item in data["data"]]

    def complete(self, prompt: str) -> str:
        """Devuelve el mensaje del asistente para el prompt."""
        payload = {
            "model": self._chat_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_tokens": 512,
            **self._chat_extra,
        }
        data = self._post("/chat/completions", payload)
        return data["choices"][0]["message"]["content"].strip()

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
