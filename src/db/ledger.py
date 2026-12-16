"""Append-only, hash-chained entries for experiment events."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from psycopg.types.json import Jsonb

GENESIS_HASH = "0" * 64
_LEDGER_LOCK_ID = 0x5345454447554152


def latest_head(connection: Any) -> dict[str, Any] | None:
    """Return the transaction-visible ledger head for internal checkpointing."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT sequence_id, current_hash, timestamp
              FROM ledger_entries
             ORDER BY sequence_id DESC
             LIMIT 1
            """
        )
        row = cursor.fetchone()
    if row is None:
        return None
    sequence_id, current_hash, timestamp = row
    return {
        "sequence_id": sequence_id,
        "current_hash": current_hash,
        "timestamp": timestamp.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z"),
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def append_entry(
    connection: Any, event_type: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Append and return a ledger entry; the caller owns the transaction.

    The transaction-scoped advisory lock serializes writers so each entry
    hashes the previous committed entry in the chain.
    """
    if not isinstance(event_type, str) or not event_type.strip():
        raise ValueError("event_type must be a non-empty string")
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary")

    _ = _canonical_json(payload)
    timestamp = datetime.now(timezone.utc)
    timestamp_text = timestamp.isoformat(timespec="microseconds").replace("+00:00", "Z")

    with connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(%s)", (_LEDGER_LOCK_ID,))
        cursor.execute(
            """
            SELECT current_hash
              FROM ledger_entries
             ORDER BY sequence_id DESC
             LIMIT 1
            """
        )
        previous = cursor.fetchone()
        prev_hash = previous[0] if previous else GENESIS_HASH
        hash_input = {
            "event_type": event_type,
            "payload": payload,
            "prev_hash": prev_hash,
            "timestamp": timestamp_text,
        }
        current_hash = (
            "sha256:"
            + hashlib.sha256(_canonical_json(hash_input).encode("utf-8")).hexdigest()
        )

        cursor.execute(
            """
            INSERT INTO ledger_entries
                   (timestamp, event_type, payload, prev_hash, current_hash)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING sequence_id, entry_id::text
            """,
            (
                timestamp,
                event_type,
                Jsonb(payload),
                prev_hash,
                current_hash,
            ),
        )
        sequence_id, entry_id = cursor.fetchone()

    return {
        "sequence_id": sequence_id,
        "entry_id": entry_id,
        "timestamp": timestamp_text,
        "event_type": event_type,
        "payload": payload,
        "prev_hash": prev_hash,
        "current_hash": current_hash,
    }
