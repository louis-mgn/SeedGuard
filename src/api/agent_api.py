"""AgentAPI: the routes only the cluster agent calls. Every route needs the agent token."""

from __future__ import annotations

import os
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel, Field

from src.api.shared import load_manifest
from src.db import agents as agents_db
from src.db import connect, experiments


def require_agent_token(
    authorization: str | None = Header(default=None),
) -> None:
    """Reject agent routes unless Authorization matches ``SEEDGUARD_AGENT_TOKEN``."""
    expected = os.environ.get("SEEDGUARD_AGENT_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="SEEDGUARD_AGENT_TOKEN is not configured on the API.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    got = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(got, expected):
        raise HTTPException(status_code=401, detail="Invalid agent token.")


router = APIRouter(prefix="/agent", dependencies=[Depends(require_agent_token)])


class LeaseBody(BaseModel):
    agent_id: str = Field(min_length=1)
    adapters: list[str] = Field(default_factory=list)  # empty = any adapter
    checkpoints: dict[str, list[str]] = Field(default_factory=dict)


class HeartbeatBody(BaseModel):
    agent_id: str = Field(min_length=1)


class JobResultBody(BaseModel):
    train_seed: int
    attempt: int = Field(default=1, ge=1)
    result: dict[str, Any]  # full runner JSON (status, metrics, …)


class DecisionBody(BaseModel):
    payload: dict[str, Any]  # output of decide()


class CompleteBody(BaseModel):
    status: str = Field(pattern="^(completed|failed|cancelled)$")
    stop_info: dict[str, Any] | None = None


@router.post("/experiments/lease", response_model=None)
def agent_lease(body: LeaseBody):
    """Claim the oldest matching queued experiment, or 204 if the queue is empty."""
    with connect() as connection:
        agents_db.upsert_agent(
            connection,
            agent_id=body.agent_id,
            adapters=body.adapters,
            checkpoints=body.checkpoints,
        )
        leased = experiments.lease_experiment(
            connection,
            agent_id=body.agent_id,
            adapters=body.adapters,
            checkpoints=body.checkpoints,
        )
        if leased is None:
            connection.commit()
            return Response(status_code=204)
        connection.commit()
    try:
        defaults = load_manifest(leased["adapter"]).resources
    except ValueError:
        defaults = {}
    resources = {**defaults, **(leased.get("resources") or {})}
    evaluate_time = resources.pop("time_evaluate", None)
    if evaluate_time and (leased.get("spec") or {}).get("mode") == "evaluate":
        resources["time"] = evaluate_time
    leased["resources"] = resources
    return leased


@router.post("/experiments/{experiment_id}/heartbeat")
def agent_heartbeat(experiment_id: str, body: HeartbeatBody) -> dict[str, Any]:
    """Extend the lease and report whether cancel was requested."""
    with connect() as connection:
        result = experiments.heartbeat_experiment(
            connection, experiment_id, agent_id=body.agent_id
        )
        if result is None:
            raise HTTPException(
                status_code=409,
                detail="No active lease for this agent on that experiment.",
            )
        connection.commit()
    return result


@router.post("/experiments/{experiment_id}/jobs")
def agent_post_job(experiment_id: str, body: JobResultBody) -> dict[str, Any]:
    """Store one train-seed result JSON (idempotent on experiment/seed/attempt)."""
    with connect() as connection:
        if experiments.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        stored = experiments.save_experiment_job(
            connection,
            experiment_id,
            train_seed=body.train_seed,
            attempt=body.attempt,
            result=body.result,
        )
        connection.commit()
    return stored


@router.post("/experiments/{experiment_id}/decisions")
def agent_post_decision(experiment_id: str, body: DecisionBody) -> dict[str, Any]:
    """Append one ``decide()`` payload for auditing / resume."""
    with connect() as connection:
        if experiments.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        saved = experiments.save_decision(connection, experiment_id, body.payload)
        connection.commit()
    return saved


@router.post("/experiments/{experiment_id}/complete")
def agent_complete(experiment_id: str, body: CompleteBody) -> dict[str, Any]:
    """Mark the experiment terminal and clear the lease."""
    with connect() as connection:
        if experiments.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        ok = experiments.complete_experiment(
            connection,
            experiment_id,
            status=body.status,
            stop_info=body.stop_info,
        )
        if not ok:
            raise HTTPException(status_code=409, detail="Experiment already finished.")
        connection.commit()
    return {"experiment_id": experiment_id, "status": body.status}
