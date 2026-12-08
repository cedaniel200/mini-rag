"""Prepara una rama de práctica sin las pruebas de evaluación.

Crea la rama ``practice`` desde el estado actual, elimina ``evals/`` y deja el
workflow de evaluación como ``eval.yml.example``. Es idempotente: si no hay
nada que quitar, la rama se crea igual.

Uso:
    uv run python scripts/prepare_practice.py [--push]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

BRANCH = "practice"
EVALS_DIR = Path("evals")
WORKFLOW = Path(".github/workflows/eval.yml")
WORKFLOW_EXAMPLE = Path(".github/workflows/eval.yml.example")
COMMIT_MESSAGE = "chore: prepara la rama de práctica sin evals"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prepare_practice",
        description="Crea la rama de práctica sin las pruebas de evaluación.",
    )
    parser.add_argument("--push", action="store_true", help="publica la rama en origin")
    args = parser.parse_args(argv)

    try:
        root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    except RuntimeError:
        print("Error: no estás dentro de un repositorio git.", file=sys.stderr)
        return 1

    if _git(root, "status", "--porcelain"):
        print(
            "Error: el árbol no está limpio. Haz commit o stash antes de continuar.",
            file=sys.stderr,
        )
        return 1

    if _branch_exists(root, BRANCH):
        _git(root, "checkout", BRANCH)
        print(f"La rama {BRANCH} ya existía; te dejo en ella.")
    else:
        _git(root, "checkout", "-b", BRANCH)
        print(f"Rama {BRANCH} creada.")

    if _remove_evals(root):
        _git(root, "add", "-A")
        _git(root, "commit", "-m", COMMIT_MESSAGE)
        print("Evaluaciones eliminadas y guardadas en un commit.")
    else:
        print("No había evaluaciones que quitar: la rama ya estaba limpia.")

    if args.push:
        try:
            _git(root, "push", "-u", "origin", BRANCH)
        except RuntimeError as error:
            print(f"Error al publicar la rama: {error}", file=sys.stderr)
            return 1
        print("Rama publicada en origin.")

    print(f"\nEstás en {BRANCH}. Siguiente paso: escribe tu eval y haz commit.")
    return 0


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def _branch_exists(root: Path, name: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{name}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _remove_evals(root: Path) -> bool:
    changed = False

    evals = root / EVALS_DIR
    if evals.exists():
        shutil.rmtree(evals)
        changed = True

    workflow = root / WORKFLOW
    example = root / WORKFLOW_EXAMPLE
    if workflow.exists():
        if example.exists():
            workflow.unlink()
        else:
            workflow.rename(example)
        changed = True

    return changed


if __name__ == "__main__":
    raise SystemExit(main())
