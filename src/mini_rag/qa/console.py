"""Utilidades de consola compartidas por los comandos internos."""

from __future__ import annotations

import sys


def use_utf8() -> None:
    """Fuerza UTF-8 en la salida aunque la consola use otra página de códigos."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def fail(message: str) -> int:
    """Escribe el error en la salida de error y devuelve el código de fallo."""
    print(f"Error: {message}", file=sys.stderr)
    return 1
