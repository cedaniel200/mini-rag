"""Contrato de la salida de automatización.

Los comandos de ``mini_rag.qa`` imprimen un JSON estable y versionado, para que
un pipeline lo lea sin depender del texto de la respuesta.
"""

from __future__ import annotations

from collections.abc import Sequence

from mini_rag.domain.models import Answer, Citation

SCHEMA = 1
_SCORE_DECIMALS = 6


def citation_payload(citation: Citation) -> dict[str, object]:
    """Devuelve los datos de una cita tal como viajan en el JSON."""
    return {
        "id": citation.chunk_id,
        "section": citation.section,
        "text": citation.text,
        "score": round(citation.score, _SCORE_DECIMALS),
    }


def retrieve_payload(question: str, citations: Sequence[Citation]) -> dict[str, object]:
    """Arma la salida de ``retrieve``: la pregunta y lo recuperado."""
    return {
        "schema": SCHEMA,
        "question": question,
        "citations": [citation_payload(citation) for citation in citations],
    }


def answer_payload(question: str, answer: Answer, model: str) -> dict[str, object]:
    """Arma la salida de ``trace``: la respuesta, el modelo y sus citas."""
    return {
        "schema": SCHEMA,
        "question": question,
        "answer": answer.text,
        "model": model,
        "citations": [citation_payload(citation) for citation in answer.citations],
    }
