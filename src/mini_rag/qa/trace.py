"""Imprime la traza de una pregunta: respuesta, modelo y citas.

Uso:
    python -m mini_rag.qa.trace "¿Cuánta agua tiene la miel?"

Es la salida que consume el pipeline. La interfaz para un usuario es
``mini-rag ask``.
"""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from mini_rag.domain.errors import StaleIndexError
from mini_rag.infrastructure.outbound.providers.config import ChatConfig
from mini_rag.infrastructure.settings import Settings
from mini_rag.infrastructure.wiring import build_ask, build_freshness_check
from mini_rag.qa.console import fail, use_utf8
from mini_rag.qa.payload import answer_payload


def main(argv: list[str] | None = None) -> int:
    """Resuelve la pregunta y escribe la traza en ``stdout``."""
    parser = argparse.ArgumentParser(
        prog="mini_rag.qa.trace",
        description="Imprime en JSON la respuesta, el modelo y los fragmentos usados.",
    )
    parser.add_argument("question", nargs="+", help="la pregunta")
    args = parser.parse_args(argv)

    load_dotenv()
    use_utf8()
    question = " ".join(args.question)

    try:
        settings = Settings.from_env()
        build_freshness_check(settings)()
        answer = build_ask(settings)(question)
    except StaleIndexError as error:
        return fail(f"{error}. Ejecuta `mini-rag-ingest`.")
    except (ValueError, OSError) as error:
        return fail(str(error))

    payload = answer_payload(question, answer, ChatConfig.model_from_env())
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
