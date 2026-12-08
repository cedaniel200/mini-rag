"""Configuración del adaptador de NVIDIA."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95


@dataclass(frozen=True, slots=True)
class NvidiaConfig:
    """Valores que necesita el cliente de NVIDIA."""

    api_key: str
    chat_model: str
    embedding_model: str
    temperature: float
    top_p: float

    @classmethod
    def from_env(cls) -> NvidiaConfig:
        api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY no está definida. Copia .env.example a .env y completa el valor."
            )
        return cls(
            api_key=api_key,
            chat_model=os.getenv("MINI_RAG_MODEL", DEFAULT_MODEL),
            embedding_model=os.getenv("MINI_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            temperature=float(os.getenv("MINI_RAG_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            top_p=float(os.getenv("MINI_RAG_TOP_P", str(DEFAULT_TOP_P))),
        )
