"""Versioned provenance snapshots shared by runners and the database API."""

from __future__ import annotations

import json
from typing import Any


def fingerprint_snapshot(
    adapter_name: str,
    backbone_name: str,
    *,
    details: Any = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    if error is None:
        if not isinstance(details, dict):
            raise TypeError("adapter fingerprint must be a dictionary")
        _ = json.dumps(details, sort_keys=True, separators=(",", ":"), allow_nan=False)
        status = "available"
        error_details = None
    else:
        details = None
        status = "unavailable"
        error_details = {
            "type": type(error).__name__,
            "message": str(error),
        }

    return {
        "schema_version": 1,
        "status": status,
        "adapter": adapter_name,
        "backbone": backbone_name,
        "details": details,
        "error": error_details,
    }


def normalize_fingerprint(
    value: Any, adapter_name: str, backbone_name: str
) -> dict[str, Any]:
    """Wrap legacy adapter details and explicitly represent absent/invalid data."""
    if value is None:
        return fingerprint_snapshot(
            adapter_name,
            backbone_name,
            error=ValueError("worker did not report a fingerprint"),
        )

    if (
        isinstance(value, dict)
        and value.get("schema_version") == 1
        and value.get("status") in {"available", "unavailable"}
    ):
        try:
            _ = json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            return value
        except (TypeError, ValueError) as error:
            return fingerprint_snapshot(adapter_name, backbone_name, error=error)

    try:
        return fingerprint_snapshot(adapter_name, backbone_name, details=value)
    except (TypeError, ValueError) as error:
        return fingerprint_snapshot(adapter_name, backbone_name, error=error)


def capture_fingerprint(adapter: Any, adapter_name: str, backbone_name: str) -> dict:
    """Collect provenance before work starts without failing the run if it fails."""
    try:
        details = adapter.fingerprint()
    except Exception as error:
        return fingerprint_snapshot(adapter_name, backbone_name, error=error)
    return normalize_fingerprint(details, adapter_name, backbone_name)
