"""Estructuras de datos del núcleo.

Son datos planos: sin red, sin almacenamiento, sin framework.
Mantenerlos aquí permite probar el resto de la app sin E/S.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """Un fragmento del documento, listo para vectorizar."""

    section: str
    text: str

    def __post_init__(self) -> None:
        if not self.section.strip():
            raise ValueError("la sección no puede estar vacía")
        if not self.text.strip():
            raise ValueError("el texto no puede estar vacío")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Un fragmento devuelto por el índice, con su puntuación."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Answer:
    """La respuesta final y las secciones de las que se construyó."""

    text: str
    sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("el texto no puede estar vacío")
