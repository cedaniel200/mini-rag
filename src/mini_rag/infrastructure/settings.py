"""Configuración leída del entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b"
DEFAULT_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_ENABLE_THINKING = False
DEFAULT_DOCUMENT = "documento.md"
DEFAULT_INDEX_DIR = "index"
DEFAULT_TOP_K = 3


@dataclass(frozen=True, slots=True)
class Settings:
    """Valores que la app necesita para arrancar."""

    api_key: str
    chat_model: str
    embedding_model: str
    document_path: Path
    index_dir: Path
    top_k: int
    temperature: float
    top_p: float
    enable_thinking: bool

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
            index_dir=Path(os.getenv("MINI_RAG_INDEX_DIR", DEFAULT_INDEX_DIR)),
            top_k=int(os.getenv("MINI_RAG_TOP_K", str(DEFAULT_TOP_K))),
            temperature=float(os.getenv("MINI_RAG_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            top_p=float(os.getenv("MINI_RAG_TOP_P", str(DEFAULT_TOP_P))),
            enable_thinking=_as_bool(
                os.getenv("MINI_RAG_ENABLE_THINKING", str(DEFAULT_ENABLE_THINKING))
            ),
        )


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}
