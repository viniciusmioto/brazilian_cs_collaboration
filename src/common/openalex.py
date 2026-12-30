"""A small OpenAlex client that never turns a failed request into data.

In an earlier version of this study, failed requests became zero counts or were
skipped. Here a request either returns a complete, valid response or raises.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime

import requests

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
LONGEST_WAIT_SECONDS = 120


class OpenAlexError(RuntimeError):
    """The API did not return a usable response."""


class OpenAlexClient:
    """Sends requests and returns each response together with how it was obtained."""

    def __init__(self, api_key: str, base_url: str, timeout_seconds: int, max_attempts: int):
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._local = threading.local()  # one HTTP session per thread

    def get(self, path: str, params: dict) -> dict:
        """Request `path` and return `{request, retrieved_at, response}`.

        The key travels in a header, so it never reaches the stored request.
        """
        problem = ""
        for attempt in range(1, self._max_attempts + 1):
            wait = min(2**attempt, LONGEST_WAIT_SECONDS)
            try:
                reply = self._session().get(
                    f"{self._base_url}/{path}", params=params, timeout=self._timeout
                )
                if reply.status_code == 200:
                    return {
                        "request": {"path": path, "params": params},
                        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "response": reply.json(),
                    }
                problem = f"HTTP {reply.status_code}: {reply.text[:300]}"
                if reply.status_code not in RETRYABLE_STATUS:
                    break
                # New accounts may spend $0.10 every 5 minutes. The API then says
                # "retry in 1 second", so we never wait less than the backoff.
                wait = max(wait, _seconds_to_wait(reply))
                if wait > LONGEST_WAIT_SECONDS:
                    problem += f" (retry only after {wait} s: daily budget used up?)"
                    break
            except (requests.ConnectionError, requests.Timeout, ValueError) as error:
                problem = f"{type(error).__name__}: {error}"
            if attempt < self._max_attempts:
                time.sleep(wait)
        raise OpenAlexError(f"{path} {params} failed. {problem}")

    def pages(self, path: str, params: dict) -> Iterator[dict]:
        """Follow the cursor and yield every page of a list or of a `group_by`."""
        cursor = "*"
        while cursor:
            page = self.get(path, {**params, "cursor": cursor})
            yield page
            has_items = page["response"].get("results") or page["response"].get("group_by")
            cursor = page["response"]["meta"].get("next_cursor") if has_items else None

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self._headers)
        return self._local.session


def _seconds_to_wait(reply: requests.Response) -> int:
    """The wait requested by the API, or 0 when it does not say."""
    try:
        return int(reply.headers.get("Retry-After", 0))
    except ValueError:
        return 0


def short_id(openalex_url: str | None) -> str | None:
    """`https://openalex.org/subfields/1702` -> `1702`. Leaves plain values alone."""
    return openalex_url.rsplit("/", 1)[-1] if openalex_url else None
