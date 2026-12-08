"""Configuración leída del entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"
DEFAULT_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
DEFAULT_DOCUMENT = "documento.md"
DEFAULT_TOP_K = 3


@dataclass(frozen=True, slots=True)
class Settings:
    """Valores que la app necesita para arrancar."""

    api_key: str
    chat_model: str
    embedding_model: str
    document_path: Path
    top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY no está definida. Copia .env.example a .env y completa el valor."
            )
        return cls(
            api_key=api_key,
            chat_model=os.getenv("MINI_RAG_MODEL", DEFAULT_MODEL),
            embedding_model=os.getenv("MINI_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            document_path=Path(os.getenv("MINI_RAG_DOCUMENT", DEFAULT_DOCUMENT)),
            top_k=int(os.getenv("MINI_RAG_TOP_K", str(DEFAULT_TOP_K))),
        )
