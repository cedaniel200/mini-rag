"""Manifiesto del índice: qué versión del documento está indexada."""

from __future__ import annotations

import json
from pathlib import Path

_MANIFEST_FILE = "manifest.json"


class JsonManifest:
    """``IndexManifest`` guardado en un archivo junto al índice."""

    def __init__(self, path: Path) -> None:
        self._file = path / _MANIFEST_FILE

    def digest(self) -> str | None:
        if not self._file.exists():
            return None
        data = json.loads(self._file.read_text(encoding="utf-8"))
        return data.get("digest")

    def save(self, digest: str) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(
            json.dumps({"digest": digest}, indent=2), encoding="utf-8"
        )
