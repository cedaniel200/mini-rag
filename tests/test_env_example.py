import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "src" / "mini_rag"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
_ENV_NAME = re.compile(r"MINI_RAG_[A-Z0-9_]+")


def test_env_example_lists_every_environment_variable_used_by_the_app():
    used: set[str] = set()
    for path in SOURCE.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        used.update(_ENV_NAME.findall(path.read_text(encoding="utf-8")))

    documented = set(_ENV_NAME.findall(ENV_EXAMPLE.read_text(encoding="utf-8")))

    assert used - documented == set(), f"Faltan en .env.example: {sorted(used - documented)}"
    assert documented - used == set(), f"Sobran en .env.example: {sorted(documented - used)}"
