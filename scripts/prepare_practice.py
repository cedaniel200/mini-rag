"""Prepara una copia de práctica sin las pruebas de evaluación.

Dentro de un repositorio git crea la rama ``practice`` desde el estado actual.
Fuera de git (por ejemplo, tras descargar el ZIP) solo limpia los archivos, sin
rama ni commit. En ambos casos elimina ``evals/`` y deja el workflow de
evaluación como ``eval.yml.example``.

Es idempotente: si no hay nada que quitar, sigue sin fallar.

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
        description=(
            "Quita las pruebas de evaluación. En un repositorio git crea la rama "
            "practice; fuera de git solo limpia los archivos."
        ),
    )
    parser.add_argument("--push", action="store_true", help="publica la rama en origin")
    args = parser.parse_args(argv)

    root = _repo_root()
    if root is None:
        return _clean_without_git(args.push)
    return _clean_with_git(root, args.push)


def _clean_without_git(push: bool) -> int:
    if push:
        print(
            "Error: no estás dentro de un repositorio git, así que no hay rama que publicar. "
            "Vuelve a ejecutar el script sin --push.",
            file=sys.stderr,
        )
        return 1

    root = Path.cwd()
    print("No estás dentro de un repositorio git: se limpian los archivos sin crear rama.")

    if _remove_evals(root):
        print("Evaluaciones eliminadas.")
    else:
        print("No había evaluaciones que quitar.")

    print("\nSiguiente paso: escribe tu eval y sigue trabajando en esta carpeta.")
    return 0


def _clean_with_git(root: Path, push: bool) -> int:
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

    if push:
        try:
            _git(root, "push", "-u", "origin", BRANCH)
        except RuntimeError as error:
            print(f"Error al publicar la rama: {error}", file=sys.stderr)
            return 1
        print("Rama publicada en origin.")

    print(f"\nEstás en {BRANCH}. Siguiente paso: escribe tu eval y haz commit.")
    return 0


def _repo_root() -> Path | None:
    """Devuelve la raíz del repositorio o ``None`` si no hay git."""
    try:
        return Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    except (RuntimeError, OSError):
        return None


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
