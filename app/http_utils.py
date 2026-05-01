from __future__ import annotations

import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_ATTEMPTS = 3
MAX_RETRY_DELAY_SECONDS = 5.0


def request_with_retries(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    **kwargs: Any,
) -> httpx.Response:
    attempts = max(1, attempts)
    last_error: httpx.RequestError | None = None

    for attempt in range(attempts):
        try:
            response = client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            last_error = exc
            if attempt == attempts - 1:
                raise
            time.sleep(_network_retry_delay(attempt))
            continue

        if response.status_code not in RETRYABLE_STATUS_CODES or attempt == attempts - 1:
            return response

        delay = _response_retry_delay(response, attempt)
        response.close()
        time.sleep(delay)

    if last_error is not None:
        raise last_error
    raise RuntimeError("request retry loop exited unexpectedly")


def _network_retry_delay(attempt: int) -> float:
    return min(0.25 * (2**attempt), MAX_RETRY_DELAY_SECONDS)


def _response_retry_delay(response: httpx.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        parsed = _parse_retry_after(retry_after)
        if parsed is not None:
            return min(parsed, MAX_RETRY_DELAY_SECONDS)
    return _network_retry_delay(attempt)


def _parse_retry_after(value: str) -> float | None:
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    return max(0.0, retry_at.timestamp() - time.time())
