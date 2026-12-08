"""Cliente de la API de NVIDIA.

El endpoint es compatible con el de OpenAI, así que el mismo cliente cubre los
dos puertos: ``Embedder`` para la recuperación y ``LanguageModel`` para la
respuesta.
"""

from __future__ import annotations

from collections.abc import Sequence

import requests

from mini_rag.infrastructure.nvidia.config import NvidiaConfig

BASE_URL = "https://integrate.api.nvidia.com/v1"


class NvidiaClient:
    """Envoltorio pequeño sobre los dos endpoints que necesita la app."""

    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        base_url: str = BASE_URL,
        session: requests.Session | None = None,
        timeout: float = 60.0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> None:
        if not api_key.strip():
            raise ValueError("la clave de API no puede estar vacía")
        self._api_key = api_key
        self._chat_model = chat_model
        self._embedding_model = embedding_model
        self._base_url = base_url.rstrip("/")
        self._session = session or requests.Session()
        self._timeout = timeout
        self._temperature = temperature
        self._top_p = top_p
        self._enable_thinking = enable_thinking

    @classmethod
    def from_config(cls, config: NvidiaConfig) -> NvidiaClient:
        """Construye el cliente a partir de su configuración."""
        return cls(
            api_key=config.api_key,
            chat_model=config.chat_model,
            embedding_model=config.embedding_model,
            temperature=config.temperature,
            top_p=config.top_p,
            enable_thinking=config.enable_thinking,
        )

    def embed(self, texts: Sequence[str], input_type: str = "query") -> list[list[float]]:
        """Devuelve un vector por texto. Usa ``passage`` al indexar fragmentos."""
        payload = {
            "model": self._embedding_model,
            "input": list(texts),
            "input_type": input_type,
            "modality": "text",
            "encoding_format": "float",
            "truncate": "END",
        }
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
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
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
