"""Core data structures.

They are plain data: no network, no storage, no framework.
Keeping them here means the rest of the app can be tested without I/O.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """A section of the source document, ready to be embedded."""

    section: str
    text: str

    def __post_init__(self) -> None:
        if not self.section.strip():
            raise ValueError("section cannot be empty")
        if not self.text.strip():
            raise ValueError("text cannot be empty")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk returned by the index, with its similarity score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Answer:
    """The final answer and the sections it was built from."""

    text: str
    sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("text cannot be empty")
