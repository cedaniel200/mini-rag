"""Pruebas de arquitectura: contratos de Import Linter y pureza del núcleo."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from importlinter.cli import lint_imports

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = PROJECT_ROOT / "src" / "mini_rag"
_STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def test_import_linter_contracts():
    exit_code = lint_imports(
        config_filename=str(PROJECT_ROOT / "pyproject.toml"),
        no_cache=True,
        no_logo=True,
    )

    assert exit_code == 0, "Algún contrato de arquitectura de Import Linter está roto"


def test_domain_and_application_only_use_the_standard_library():
    violations: list[str] = []
    for layer in ("domain", "application"):
        for path in sorted((PACKAGE / layer).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            relative = path.relative_to(PACKAGE)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    top = name.split(".", 1)[0]
                    if top and top not in _STDLIB and top != "mini_rag":
                        violations.append(f"{relative}:{node.lineno}: importa {name!r}")

    assert violations == [], "El núcleo importa dependencias externas:\n" + "\n".join(violations)
