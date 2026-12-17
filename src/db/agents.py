from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from psycopg.types.json import Jsonb

ONLINE_SECONDS = 90


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def upsert_agent(
    connection: Any,
    *,
    agent_id: str,
    adapters: list[str],
    checkpoints: dict[str, list[str]],
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO agents (agent_id, adapters, checkpoints, last_seen_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (agent_id) DO UPDATE
               SET adapters = EXCLUDED.adapters,
                   checkpoints = EXCLUDED.checkpoints,
                   last_seen_at = EXCLUDED.last_seen_at
            """,
            (agent_id, Jsonb(adapters), Jsonb(checkpoints), _utcnow()),
        )


def list_agents(connection: Any) -> list[dict[str, Any]]:
    cutoff = _utcnow() - timedelta(seconds=ONLINE_SECONDS)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT agent_id, adapters, checkpoints, last_seen_at,
                   last_seen_at >= %s AS online
              FROM agents
             ORDER BY last_seen_at DESC
            """,
            (cutoff,),
        )
        return [
            {
                "agent_id": agent_id,
                "adapters": adapters or [],
                "checkpoints": reported or {},
                "last_seen_at": last_seen.isoformat() if last_seen else None,
                "online": online,
            }
            for agent_id, adapters, reported, last_seen, online in cursor.fetchall()
        ]


def checkpoints_for(
    connection: Any, adapter: str, *, agent_id: str | None = None
) -> list[str]:
    found: set[str] = set()
    for agent in list_agents(connection):
        if agent["online"] and agent_id in (None, agent["agent_id"]):
            found.update(agent["checkpoints"].get(adapter) or [])
    return sorted(found)
