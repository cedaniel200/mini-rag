"""Prompt que se envía al modelo.

Seis reglas, ni una más: cada una es fácil de verificar y el modelo tiene poco
margen para improvisar.
"""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import Chunk

INSTRUCTIONS = """Eres un asistente que responde preguntas sobre el documento adjunto.

1. Saluda al inicio de todas las respuestas y cierra con una despedida (por ejemplo, «Hasta luego»).
2. La información de la respuesta sale del documento; no inventes datos.
3. Si la respuesta no está, di: "No aparece en el documento."
4. Si la pregunta no trata sobre el tema, dilo y pide que la reformule.
5. Conserva las condiciones del documento: si un dato depende de un umbral, un rango o
   una temperatura, dilo. No presentes como absoluto lo que la fuente condiciona.
6. Responde en dos o tres frases."""

NO_ANSWER = "No aparece en el documento."


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    """Une las instrucciones, las secciones recuperadas y la pregunta."""
    context = "\n\n".join(f"## {chunk.section}\n{chunk.text}" for chunk in chunks)
    return f"{INSTRUCTIONS}\n\nDocumento:\n{context}\n\nPregunta: {question}"
