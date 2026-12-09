"""Imprime los fragmentos que el índice devuelve para una pregunta.

Uso:
    python -m mini_rag.qa.retrieve "¿Cuánta agua tiene la miel?"

Mide la recuperación sin llamar al modelo de chat: solo vectoriza la pregunta.
"""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from mini_rag.domain.errors import StaleIndexError
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_freshness_check, build_retrieve
from mini_rag.qa.console import fail, use_utf8
from mini_rag.qa.payload import retrieve_payload


def main(argv: list[str] | None = None) -> int:
    """Recupera los fragmentos y escribe el JSON en ``stdout``."""
    parser = argparse.ArgumentParser(
        prog="mini_rag.qa.retrieve",
        description="Imprime en JSON los fragmentos recuperados, sin llamar al modelo.",
    )
    parser.add_argument("question", nargs="+", help="la pregunta")
    args = parser.parse_args(argv)

    load_dotenv()
    use_utf8()
    question = " ".join(args.question)

    try:
        settings = Settings.from_env()
        build_freshness_check(settings)()
        citations = build_retrieve(settings)(question)
    except StaleIndexError as error:
        return fail(f"{error}. Ejecuta `mini-rag ingest`.")
    except (ValueError, OSError) as error:
        return fail(str(error))

    print(json.dumps(retrieve_payload(question, citations), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
