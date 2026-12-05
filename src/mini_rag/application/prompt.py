"""Prompt sent to the model.

Four rules, no more: each one is easy to verify and the model has little room
to improvise.
"""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import Chunk

INSTRUCTIONS = """Eres un asistente que responde preguntas sobre el documento adjunto.

1. Saluda al inicio y despídete al final.
2. La información de la respuesta sale del documento; no inventes datos.
3. Si la respuesta no está, di: "No aparece en el documento."
4. Si la pregunta no trata sobre el tema, dilo y pide que la reformule."""

NO_ANSWER = "No aparece en el documento."


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    """Join the instructions, the retrieved sections and the question."""
    context = "\n\n".join(f"## {chunk.section}\n{chunk.text}" for chunk in chunks)
    return f"{INSTRUCTIONS}\n\nDocumento:\n{context}\n\nPregunta: {question}"
