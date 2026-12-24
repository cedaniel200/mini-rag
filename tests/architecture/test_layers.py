"""Pruebas de arquitectura: dirección de dependencias entre capas."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "mini_rag"

# Prefijos de módulos internos (sin ``mini_rag.``) que cada capa puede importar.
ALLOWED = {
    "domain": ("domain",),
    "application": ("application", "domain"),
    "infrastructure.inbound": (
        "infrastructure.inbound",
        "domain",
        "application",
        "infrastructure.presentation",
        "infrastructure.settings",
        "infrastructure.wiring",
    ),
    "infrastructure.outbound": ("infrastructure.outbound", "domain"),
    "infrastructure.presentation": ("infrastructure.presentation", "domain"),
    "infrastructure.settings": (),
    "infrastructure.wiring": (
        "infrastructure.wiring",
        "domain",
        "application",
        "infrastructure.outbound",
        "infrastructure.settings",
    ),
    "infrastructure": (),
    "qa": (
        "qa",
        "domain",
        "application",
        "infrastructure.outbound",
        "infrastructure.presentation",
        "infrastructure.settings",
        "infrastructure.wiring",
    ),
    "root": (),
}

_TOP_PACKAGES = {"domain", "application", "infrastructure", "qa"}


def _layer(relative: Path) -> str:
    text = relative.as_posix()
    if text == "__init__.py":
        return "root"
    if text.startswith(("domain/", "application/", "qa/")):
        return text.split("/", 1)[0]
    if text.startswith("infrastructure/"):
        rest = text.removeprefix("infrastructure/")
        if rest == "__init__.py":
            return "infrastructure"
        if rest == "settings.py":
            return "infrastructure.settings"
        if rest == "wiring.py":
            return "infrastructure.wiring"
        for area in ("inbound", "outbound", "presentation"):
            if rest.startswith(f"{area}/"):
                return f"infrastructure.{area}"
    raise ValueError(f"módulo fuera de las capas conocidas: {text}")


def _module_parts(path: Path) -> list[str]:
    relative = path.relative_to(PACKAGE.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def _imported_targets(tree: ast.Module, module_parts: list[str]) -> list[tuple[str, int]]:
    package = module_parts[:-1]
    targets: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend((alias.name, node.lineno) for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = package[: len(package) - (node.level - 1)]
            if node.module:
                base += node.module.split(".")
            targets.append((".".join(base), node.lineno))
            continue
        module = node.module or ""
        if module == "mini_rag":
            for alias in node.names:
                if alias.name in _TOP_PACKAGES:
                    targets.append((f"mini_rag.{alias.name}", node.lineno))
            continue
        targets.append((module, node.lineno))
    return targets


def _allowed(layer: str, relative: str) -> bool:
    return any(relative == prefix or relative.startswith(f"{prefix}.") for prefix in ALLOWED[layer])


def _architecture_violations() -> list[str]:
    violations: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(PACKAGE)
        layer = _layer(relative)
        module_parts = _module_parts(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for target, line in _imported_targets(tree, module_parts):
            if not target.startswith("mini_rag."):
                continue
            imported = target.removeprefix("mini_rag.")
            if not _allowed(layer, imported):
                violations.append(
                    f"{relative}:{line}: la capa {layer!r} no puede importar {target!r}"
                )
    return violations


def test_every_module_belongs_to_a_known_layer():
    unknown = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            _layer(path.relative_to(PACKAGE))
        except ValueError as error:
            unknown.append(str(error))
    assert unknown == []


def test_layers_only_depend_on_allowed_layers():
    violations = _architecture_violations()
    assert violations == [], "Dependencias entre capas no permitidas:\n" + "\n".join(violations)


def test_domain_and_application_only_use_the_standard_library():
    violations = _external_violations()
    assert violations == [], "El núcleo importa dependencias externas:\n" + "\n".join(violations)


def _external_violations() -> list[str]:
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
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
                    if top and top not in stdlib and top != "mini_rag":
                        violations.append(f"{relative}:{node.lineno}: importa {name!r}")
    return violations
