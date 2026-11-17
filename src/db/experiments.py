"""Option 2 experiment queue: create, lease, results, decisions, complete.

Leaves specs.py / jobs.py unchanged (sync /experiment/run still uses those).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from psycopg.types.json import Jsonb

from src.db.specs import save_spec

DEFAULT_LEASE_SECONDS = 15 * 60


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def create_experiment(
    connection,
    config: dict[str, Any],
    *,
    stopping: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate is caller's job. Store spec + queued experiment. Returns ids."""
    spec_id, _legacy_name = save_spec(connection, config)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO experiments (spec_id, status, stopping, resources)
            VALUES (%s, 'queued', %s, %s)
            RETURNING experiment_id::text, status, created_at
            """,
            (
                spec_id,
                Jsonb(stopping) if stopping is not None else None,
                Jsonb(resources) if resources is not None else None,
            ),
        )
        experiment_id, status, created_at = cursor.fetchone()
    return {
        "experiment_id": experiment_id,
        "spec_id": str(spec_id),
        "status": status,
        "created_at": created_at.isoformat(),
    }


def get_experiment(connection, experiment_id: str) -> dict[str, Any] | None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT e.experiment_id::text, e.status, e.stopping, e.resources,
                   e.cancel_requested, e.lease_holder, e.lease_expires_at,
                   e.stop_info, e.created_at, e.completed_at,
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
        stop_info,
        created_at,
        completed_at,
        raw_config,
        adapter_name,
        backbone_name,
    ) = row
    return {
        "experiment_id": exp_id,
        "status": status,
        "stopping": stopping,
        "resources": resources,
        "cancel_requested": cancel_requested,
        "lease_holder": lease_holder,
        "lease_expires_at": lease_expires_at.isoformat() if lease_expires_at else None,
        "stop_info": stop_info,
        "created_at": created_at.isoformat() if created_at else None,
        "completed_at": completed_at.isoformat() if completed_at else None,
        "spec": raw_config,
        "adapter": adapter_name,
        "backbone": backbone_name,
    }


def list_option2_experiments(connection) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT experiment_id::text, status, created_at
            FROM experiments
            ORDER BY created_at DESC
            """
        )
        return [
            {
                "experiment_id": exp_id,
                "status": status,
                "created_at": created_at.isoformat() if created_at else None,
            }
            for exp_id, status, created_at in cursor.fetchall()
        ]


def lease_experiment(
    connection,
    *,
    agent_id: str,
    adapters: list[str] | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> dict[str, Any] | None:
    """Lease the oldest queued (or expired) experiment this agent can run.

    Returns None when nothing is available (API maps this to 204).
    """
    now = _utcnow()
    expires = now + timedelta(seconds=lease_seconds)
    adapters = adapters or []

    with connection.cursor() as cursor:
        # Expired running leases become leaseable again.
        cursor.execute(
            """
            UPDATE experiments
               SET status = 'queued',
                   lease_holder = NULL,
                   lease_expires_at = NULL
             WHERE status = 'running'
               AND lease_expires_at IS NOT NULL
               AND lease_expires_at < %s
            """,
            (now,),
        )

        if adapters:
            cursor.execute(
                """
                SELECT e.experiment_id
                  FROM experiments e
                  JOIN specs s USING (spec_id)
                 WHERE e.status = 'queued'
                   AND s.adapter_name = ANY(%s)
                 ORDER BY e.created_at
                 FOR UPDATE OF e SKIP LOCKED
                 LIMIT 1
                """,
                (adapters,),
            )
        else:
            cursor.execute(
                """
                SELECT e.experiment_id
                  FROM experiments e
                 WHERE e.status = 'queued'
                 ORDER BY e.created_at
                 FOR UPDATE OF e SKIP LOCKED
                 LIMIT 1
                """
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
                   cancel_requested = FALSE
             WHERE experiment_id = %s
            """,
            (agent_id, expires, experiment_uuid),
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
    }


def heartbeat_experiment(
    connection,
    experiment_id: str,
    *,
    agent_id: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> dict[str, Any] | None:
    now = _utcnow()
    expires = now + timedelta(seconds=lease_seconds)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET lease_expires_at = %s
             WHERE experiment_id = %s::uuid
               AND status = 'running'
               AND lease_holder = %s
         RETURNING cancel_requested
            """,
            (expires, experiment_id, agent_id),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return {
        "experiment_id": experiment_id,
        "lease_expires_at": expires.isoformat(),
        "cancel": bool(row[0]),
    }


def request_cancel(connection, experiment_id: str) -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET cancel_requested = TRUE
             WHERE experiment_id = %s::uuid
               AND status IN ('queued', 'running')
         RETURNING experiment_id
            """,
            (experiment_id,),
        )
        return cursor.fetchone() is not None


def save_experiment_job(
    connection,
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
            INSERT INTO experiment_jobs
                (experiment_id, train_seed, attempt, status, result_blob)
            VALUES (%s::uuid, %s, %s, %s, %s)
            ON CONFLICT (experiment_id, train_seed, attempt)
            DO NOTHING
            RETURNING id::text
            """,
            (experiment_id, train_seed, attempt, status, Jsonb(result)),
        )
        inserted = cursor.fetchone()
        if inserted is None:
            cursor.execute(
                """
                SELECT id::text, status FROM experiment_jobs
                 WHERE experiment_id = %s::uuid
                   AND train_seed = %s AND attempt = %s
                """,
                (experiment_id, train_seed, attempt),
            )
            job_id, existing_status = cursor.fetchone()
            return {
                "stored": False,
                "job_id": job_id,
                "status": existing_status,
            }
    return {"stored": True, "job_id": inserted[0], "status": status}


def list_experiment_jobs(connection, experiment_id: str) -> list[dict[str, Any]]:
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


def save_decision(
    connection, experiment_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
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
    connection,
    experiment_id: str,
    *,
    status: str,
    stop_info: dict[str, Any] | None = None,
) -> bool:
    if status not in {"completed", "failed", "cancelled"}:
        raise ValueError(f"invalid terminal status {status!r}")
    with connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE experiments
               SET status = %s,
                   stop_info = %s,
                   completed_at = %s,
                   lease_holder = NULL,
                   lease_expires_at = NULL
             WHERE experiment_id = %s::uuid
               AND status IN ('queued', 'running')
         RETURNING experiment_id
            """,
            (
                status,
                Jsonb(stop_info) if stop_info is not None else None,
                _utcnow(),
                experiment_id,
            ),
        )
        return cursor.fetchone() is not None


def dump_for_debug(payload: dict[str, Any]) -> str:
    """Helper for logs/tests."""
    return json.dumps(payload, sort_keys=True, default=str)
