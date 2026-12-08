"""Option 2 experiment queue against the live Azure schema.

This module is the only place that mutates Option 2 rows. The FastAPI
routes in ``src/api/option2.py`` call these helpers; the agent never
talks to Postgres directly.

Live ``experiments`` columns (do not invent extras):
  experiment_id, spec_id, status, stopping, resources,
  lease_holder, lease_expires_at, cancel_requested, stop_reason,
  created_at, updated_at

Related tables
--------------
- ``specs`` — hashed YAML config (via ``save_spec``)
- ``experiment_jobs`` — one row per (experiment, train_seed, attempt)
- ``experiment_decisions`` — audit log of ``decide()`` payloads

Status flow: ``queued`` → ``running`` (leased) → ``completed``|``failed``|``cancelled``.
Expired leases are reset to ``queued`` so another agent can pick them up.

Leaves ``specs.py`` / legacy ``jobs.py`` unchanged.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from psycopg.types.json import Jsonb

from src.db.specs import save_spec

DEFAULT_LEASE_SECONDS = 15 * 60


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def create_experiment(
    connection: Any,
    config: dict[str, Any],
    *,
    stopping: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    target_agent: str | None = None,
) -> dict[str, Any]:
    """Insert a queued experiment. Spec validation is the caller's job.

    ``stopping`` / ``resources`` are NOT NULL on Azure, so empty dicts are stored
    when the client omits them.
    """
    spec_id, _legacy_name = save_spec(connection, config)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO experiments
                   (spec_id, status, stopping, resources, target_agent, updated_at)
            VALUES (%s, 'queued', %s, %s, %s, %s)
            RETURNING experiment_id::text, status, created_at
            """,
            (
                spec_id,
                Jsonb(stopping if stopping is not None else {}),
                Jsonb(resources if resources is not None else {}),
                target_agent,
                _utcnow(),
            ),
        )
        experiment_id, status, created_at = cursor.fetchone()
    return {
        "experiment_id": experiment_id,
        "spec_id": str(spec_id),
        "status": status,
        "created_at": created_at.isoformat() if created_at else None,
    }


def get_decisions(connection: Any, experiment_id: str) -> list[dict[str, Any]] | None:
    with connection.cursor() as cursor:
        _ = cursor.execute(
            """
            SELECT decision_id::text, payload, created_at
                FROM experiment_decisions
                WHERE experiment_id = %s::uuid
                ORDER BY created_at
            """,
            (experiment_id,),
        )
        decisions = [
            {
                "decision_id": did,
                "payload": payload,
                "created_at": created.isoformat() if created else None,
            }
            for did, payload, created in cursor.fetchall()
        ]
    if not decisions:
        return None
    return decisions


def get_experiment(connection: Any, experiment_id: str) -> dict[str, Any] | None:
    """Join experiment + spec; parse ``stop_reason`` JSON into ``stop_info`` when possible."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT e.experiment_id::text, e.status, e.stopping, e.resources,
                   e.cancel_requested, e.lease_holder, e.lease_expires_at,
                   e.stop_reason, e.created_at, e.updated_at, e.target_agent,
                   s.raw_config, s.adapter_name, s.backbone_name
            FROM experiments e
            JOIN specs s USING (spec_id)
            WHERE e.experiment_id = %s::uuid
            """,
            (experiment_id,),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    (
        exp_id,
        status,
        stopping,
        resources,
        cancel_requested,
        lease_holder,
        lease_expires_at,
        stop_reason,
        created_at,
        updated_at,
        target_agent,
        raw_config,
        adapter_name,
        backbone_name,
    ) = row
    stop_info: dict[str, Any] | None
    if stop_reason is None:
        stop_info = None
    else:
        try:
            stop_info = json.loads(stop_reason)
        except TypeError, json.JSONDecodeError:
            stop_info = {"reason": stop_reason}
    return {
        "experiment_id": exp_id,
        "status": status,
        "stopping": stopping,
        "resources": resources,
        "cancel_requested": cancel_requested,
        "lease_holder": lease_holder,
        "target_agent": target_agent,
        "lease_expires_at": lease_expires_at.isoformat() if lease_expires_at else None,
        "stop_info": stop_info,
        "stop_reason": stop_reason,
        "created_at": created_at.isoformat() if created_at else None,
        "updated_at": updated_at.isoformat() if updated_at else None,
        "spec": raw_config,
        "adapter": adapter_name,
        "backbone": backbone_name,
    }


def list_experiments(connection: Any) -> list[dict[str, Any]]:
    """Newest-first id/status/created_at/adapter/backbone list (no job blobs)."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT e.experiment_id::text, e.status, e.created_at,
                   s.adapter_name, s.backbone_name
            FROM experiments e
            JOIN specs s USING (spec_id)
            ORDER BY e.created_at DESC NULLS LAST
            """
        )
        return [
            {
                "experiment_id": exp_id,
                "status": status,
                "created_at": created_at.isoformat() if created_at else None,
                "adapter": adapter_name,
                "backbone": backbone_name,
            }
            for exp_id, status, created_at, adapter_name, backbone_name in cursor.fetchall()
        ]


def lease_experiment(
    connection: Any,
    *,
    agent_id: str,
    adapters: list[str] | None = None,
    checkpoints: dict[str, list[str]] | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> dict[str, Any] | None:
    """Lease the oldest queued experiment this agent is allowed to run.

    Pinned work goes only to its agent; an unpinned ``evaluate`` needs every
    checkpoint it names reported, unless the agent reports none for that adapter.
    """
    now = _utcnow()
    expires = now + timedelta(seconds=lease_seconds)
    adapters = adapters or []
    reported = json.dumps(checkpoints or {})

    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE 'queued' END,
                   lease_holder = NULL,
                   lease_expires_at = NULL,
                   updated_at = %s
             WHERE status = 'running'
               AND lease_expires_at IS NOT NULL
               AND lease_expires_at < %s
            """,
            (now, now),
        )

        adapter_clause = "AND s.adapter_name = ANY(%s)" if adapters else ""
        params: list[Any] = [
            agent_id,
            *([adapters] if adapters else []),
            reported,
            reported,
        ]
        cursor.execute(
            f"""
            SELECT e.experiment_id
              FROM experiments e
              JOIN specs s USING (spec_id)
             WHERE e.status = 'queued'
               AND (e.target_agent IS NULL OR e.target_agent = %s)
               {adapter_clause}
               AND (s.raw_config->>'mode' IS DISTINCT FROM 'evaluate'
                    OR NOT (%s::jsonb ? s.adapter_name)
                    OR s.raw_config->'checkpoints' <@ (%s::jsonb -> s.adapter_name))
             ORDER BY e.created_at NULLS LAST
             FOR UPDATE OF e SKIP LOCKED
             LIMIT 1
            """,
            params,
        )
        row = cursor.fetchone()
        if row is None:
            return None
        (experiment_uuid,) = row

        cursor.execute(
            """
            UPDATE experiments
               SET status = 'running',
                   lease_holder = %s,
                   lease_expires_at = %s,
                   updated_at = %s
             WHERE experiment_id = %s
            """,
            (agent_id, expires, now, experiment_uuid),
        )

    detail = get_experiment(connection, str(experiment_uuid))
    assert detail is not None
    return {
        "experiment_id": detail["experiment_id"],
        "lease_expires_at": expires.isoformat(),
        "spec": detail["spec"],
        "stopping": detail["stopping"],
        "resources": detail["resources"],
        "adapter": detail["adapter"],
        # Results already stored by a previous lease holder, so the agent resumes.
        "jobs": latest_experiment_jobs(connection, detail["experiment_id"]),
    }


def heartbeat_experiment(
    connection: Any,
    experiment_id: str,
    *,
    agent_id: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> dict[str, Any] | None:
    """Extend lease for this holder; return ``cancel`` flag from ``cancel_requested``."""
    now = _utcnow()
    expires = now + timedelta(seconds=lease_seconds)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET lease_expires_at = %s,
                   updated_at = %s
             WHERE experiment_id = %s::uuid
               AND status = 'running'
               AND lease_holder = %s
         RETURNING cancel_requested
            """,
            (expires, now, experiment_id, agent_id),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return {
        "experiment_id": experiment_id,
        "lease_expires_at": expires.isoformat(),
        "cancel": bool(row[0]),
    }


def request_cancel(connection: Any, experiment_id: str) -> bool:
    """Queued → cancelled at once; running → flag the agent sees on heartbeat.

    Returns False if the experiment is already terminal (or unknown).
    """
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET cancel_requested = TRUE,
                   status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END,
                   updated_at = %s
             WHERE experiment_id = %s::uuid
               AND status IN ('queued', 'running')
         RETURNING experiment_id
            """,
            (_utcnow(), experiment_id),
        )
        return cursor.fetchone() is not None


def save_experiment_job(
    connection: Any,
    experiment_id: str,
    *,
    train_seed: int,
    attempt: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Idempotent insert: same (experiment, seed, attempt) is a no-op keep."""
    status = str(result.get("status") or "unknown")
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id::text, status FROM experiment_jobs
             WHERE experiment_id = %s::uuid
               AND train_seed = %s AND attempt = %s
             LIMIT 1
            """,
            (experiment_id, train_seed, attempt),
        )
        found = cursor.fetchone()
        if found is not None:
            return {
                "stored": False,
                "job_id": found[0],
                "status": found[1],
            }
        cursor.execute(
            """
            INSERT INTO experiment_jobs
                (experiment_id, train_seed, attempt, status, result_blob)
            VALUES (%s::uuid, %s, %s, %s, %s)
            RETURNING id::text
            """,
            (experiment_id, train_seed, attempt, status, Jsonb(result)),
        )
        job_id = cursor.fetchone()[0]
    return {"stored": True, "job_id": job_id, "status": status}


def list_experiment_jobs(connection: Any, experiment_id: str) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT train_seed, attempt, status, result_blob, created_at
              FROM experiment_jobs
             WHERE experiment_id = %s::uuid
             ORDER BY train_seed, attempt
            """,
            (experiment_id,),
        )
        return [
            {
                "train_seed": seed,
                "attempt": attempt,
                "status": status,
                "result": blob,
                "created_at": created_at.isoformat() if created_at else None,
            }
            for seed, attempt, status, blob, created_at in cursor.fetchall()
        ]


def latest_experiment_jobs(connection: Any, experiment_id: str) -> list[dict[str, Any]]:
    """One row per train seed: its highest attempt."""
    latest: dict[int, dict[str, Any]] = {}
    for job in list_experiment_jobs(connection, experiment_id):
        latest[job["train_seed"]] = job  # rows are ordered by seed, attempt
    return [latest[seed] for seed in sorted(latest)]


def seed_matrix_jobs(
    connection: Any, experiment_id: str
) -> list[dict[str, Any]] | None:
    """Option 2 jobs in the legacy ``get_jobs`` row shape (for the dashboard matrix).

    Returns None if ``experiment_id`` is not an Option 2 experiment UUID.
    """
    try:
        _ = uuid.UUID(experiment_id)
    except ValueError:
        return None
    if get_experiment(connection, experiment_id) is None:
        return None
    return [
        {
            **(job["result"] or {}),
            "train_seed": job["train_seed"],
            "status": job["status"],
            "attempt": job["attempt"],
        }
        for job in latest_experiment_jobs(connection, experiment_id)
    ]


def save_decision(
    connection: Any, experiment_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Append one decide() payload (always inserts; never overwrites)."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO experiment_decisions (experiment_id, payload)
            VALUES (%s::uuid, %s)
            RETURNING decision_id::text, created_at
            """,
            (experiment_id, Jsonb(payload)),
        )
        decision_id, created_at = cursor.fetchone()
    return {
        "decision_id": decision_id,
        "created_at": created_at.isoformat() if created_at else None,
    }


def complete_experiment(
    connection: Any,
    experiment_id: str,
    *,
    status: str,
    stop_info: dict[str, Any] | None = None,
) -> bool:
    """Terminal update. Stores ``stop_info`` as JSON text in ``stop_reason``; clears lease."""
    if status not in {"completed", "failed", "cancelled"}:
        raise ValueError(f"invalid terminal status {status!r}")
    reason = None
    if stop_info is not None:
        reason = json.dumps(stop_info, sort_keys=True, default=str)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET status = %s,
                   stop_reason = %s,
                   updated_at = %s,
                   lease_holder = NULL,
                   lease_expires_at = NULL
             WHERE experiment_id = %s::uuid
               AND status IN ('queued', 'running')
         RETURNING experiment_id
            """,
            (status, reason, _utcnow(), experiment_id),
        )
        return cursor.fetchone() is not None


def dump_for_debug(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, default=str)
