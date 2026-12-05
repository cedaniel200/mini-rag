"""Split a Markdown document into chunks, one per level-2 section.

The rule is intentionally simple: every ``##`` heading starts a chunk and the
heading itself becomes the section name. It is enough for a document written
with one idea per section, and it keeps the retrieval explainable.
"""

from __future__ import annotations

import re

from mini_rag.domain.models import Chunk

_HEADING = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def split_markdown(text: str) -> list[Chunk]:
    """Return one chunk per section, ignoring anything before the first one."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return _single_chunk(text)

    chunks: list[Chunk] = []
    for position, match in enumerate(matches):
        start = match.end()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            chunks.append(Chunk(section=match.group(1).strip(), text=body))
    return chunks


def _single_chunk(text: str) -> list[Chunk]:
    body = text.strip()
    if not body:
        return []
    return [Chunk(section="Documento", text=body)]
