"""Transporte HTTP compartido por los proveedores, con reintentos y backoff.

Reintenta errores de red recuperables y respuestas ``408``, ``429`` y ``5xx``
concretas; el resto de errores HTTP se devuelven al cliente para que aplique
``raise_for_status`` con el cuerpo de la respuesta.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable

import requests

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 60.0

_RETRYABLE_ERRORS = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


def post_with_retries(
    session: requests.Session,
    url: str,
    *,
    payload: dict,
    headers: dict[str, str],
    timeout: float,
    max_retries: int = 2,
    backoff: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    stream: bool = False,
) -> requests.Response:
    """Realiza un POST con reintentos ante errores de red y status recuperables."""
    attempt = 0
    while True:
        try:
            response = _post_once(
                session,
                url,
                payload=payload,
                headers=headers,
                timeout=timeout,
                stream=stream,
            )
        except _RETRYABLE_ERRORS as error:
            if isinstance(error, requests.exceptions.SSLError) or attempt >= max_retries:
                raise
            _wait(attempt, backoff, sleep, retry_after=None)
            attempt += 1
            continue

        if response.status_code not in RETRYABLE_STATUS_CODES or attempt >= max_retries:
            return response

        _close(response)
        _wait(attempt, backoff, sleep, retry_after=_retry_after(response))
        attempt += 1


def _post_once(
    session: requests.Session,
    url: str,
    *,
    payload: dict,
    headers: dict[str, str],
    timeout: float,
    stream: bool,
) -> requests.Response:
    if stream:
        return session.post(url, json=payload, headers=headers, timeout=timeout, stream=True)
    return session.post(url, json=payload, headers=headers, timeout=timeout)


def _wait(
    attempt: int,
    backoff: float,
    sleep: Callable[[float], None],
    *,
    retry_after: float | None,
) -> None:
    if retry_after is not None:
        delay = retry_after
    elif backoff <= 0:
        return
    else:
        jitter = random.uniform(0, backoff)
        delay = backoff * (2**attempt) + jitter
    if delay > 0:
        sleep(delay)


def _retry_after(response: object) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _close(response: object) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()
