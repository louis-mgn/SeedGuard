"""Shared HTTP helpers for the Streamlit dashboard.

Every page talks to the SeedGuard API through these helpers so we only
configure the base URL once (``SEEDGUARD_API_URL``, default localhost:8000).
"""

from __future__ import annotations

import os
from typing import Any

import requests

# Where the FastAPI process is listening. Override for a remote/Azure API.
API_URL = os.environ.get("SEEDGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")


def error_detail(response: requests.Response) -> str:
    """Best-effort human message from a failed API response."""
    content_type = response.headers.get("content-type", "")
    if "json" in content_type:
        payload = response.json()
        detail = payload.get("detail", payload)
        return detail if isinstance(detail, str) else str(detail)
    return response.text or f"HTTP {response.status_code}"


def get_json(path: str, *, timeout: float = 10) -> Any:
    """GET ``API_URL + path`` and return parsed JSON, or raise RuntimeError."""
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    if not response.ok:
        raise RuntimeError(error_detail(response))
    return response.json()


def post_json(
    path: str,
    body: dict[str, Any],
    *,
    timeout: float | None = 60,
    expected: int | None = None,
) -> tuple[requests.Response, Any]:
    """POST JSON to the API.

    ``expected`` — if set (e.g. 202 for Option 2 create), treat any other
    status as an error even when the body looks fine.
    """
    response = requests.post(
        f"{API_URL}{path}",
        json=body,
        timeout=timeout,
    )
    if expected is not None and response.status_code != expected:
        raise RuntimeError(error_detail(response))
    if expected is None and not response.ok:
        raise RuntimeError(error_detail(response))
    if not response.content:
        return response, None
    content_type = response.headers.get("content-type", "")
    payload = response.json() if "json" in content_type else None
    return response, payload
