"""Client for the NVIDIA API.

The endpoint is OpenAI-compatible, so the same client covers both ports:
``Embedder`` for the retrieval step and ``LanguageModel`` for the answer.
"""

from __future__ import annotations

from collections.abc import Sequence

import requests

BASE_URL = "https://integrate.api.nvidia.com/v1"


class NvidiaClient:
    """Small wrapper around the two endpoints this app needs."""

    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        base_url: str = BASE_URL,
        session: requests.Session | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key cannot be empty")
        self._api_key = api_key
        self._chat_model = chat_model
        self._embedding_model = embedding_model
        self._base_url = base_url.rstrip("/")
        self._session = session or requests.Session()
        self._timeout = timeout

    def embed(self, texts: Sequence[str], input_type: str = "query") -> list[list[float]]:
        """Return one vector per text. Use ``passage`` when indexing chunks."""
        payload = {
            "model": self._embedding_model,
            "input": list(texts),
            "input_type": input_type,
        }
        data = self._post("/embeddings", payload)
        return [item["embedding"] for item in data["data"]]

    def complete(self, prompt: str) -> str:
        """Return the assistant message for the prompt."""
        payload = {
            "model": self._chat_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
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
        response.raise_for_status()
        return response.json()
