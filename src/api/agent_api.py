"""AgentAPI: the routes only the cluster agent calls. Every route needs the agent token."""

from __future__ import annotations

import logging
import os
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel, Field

from src.api.shared import load_manifest
from src.api.ledger_checkpoint_dispatch import dispatch_ledger_checkpoint
from src.db import agents as agents_db
from src.db import connect, experiments
from src.db.ledger import latest_head

logger = logging.getLogger(__name__)


def agent_tokens() -> dict[str, str | None]:
    tokens: dict[str, str | None] = {}
    for segment in os.environ.get("SEEDGUARD_AGENT_TOKEN", "").split(","):
        name, sep, token = segment.partition("=")
        if sep and name.strip() and token.strip():
            tokens[token.strip()] = name.strip()
        elif not sep and name.strip():
            tokens[name.strip()] = None
    return tokens


def require_agent_token(
    authorization: str | None = Header(default=None),
) -> str | None:
    """Reject agent routes unless Authorization matches ``SEEDGUARD_AGENT_TOKEN``."""
    known = agent_tokens()
    if not known:
        raise HTTPException(
            status_code=503,
            detail="SEEDGUARD_AGENT_TOKEN is not configured on the API.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    got = authorization.removeprefix("Bearer ").strip()
    for token, owner in known.items():
        if secrets.compare_digest(got, token):
            return owner
    raise HTTPException(status_code=401, detail="Invalid agent token.")


def deny_impersonation(owner: str | None, agent_id: str | None) -> None:
    if owner is not None and agent_id is not None and owner != agent_id:
        raise HTTPException(
            status_code=403, detail=f"Token belongs to {owner!r}, not {agent_id!r}."
        )


router = APIRouter(prefix="/agent", dependencies=[Depends(require_agent_token)])


def lease_holder(connection: Any, experiment_id: str) -> str | None:
    detail = experiments.get_experiment(connection, experiment_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return detail["lease_holder"]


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
def agent_lease(body: LeaseBody, owner: str | None = Depends(require_agent_token)):
    """Claim the oldest matching queued experiment, or 204 if the queue is empty."""
    deny_impersonation(owner, body.agent_id)
    with connect() as connection:
        agents_db.upsert_agent(
            connection,
            agent_id=body.agent_id,
            adapters=body.adapters,
            checkpoints=body.checkpoints,
        )
        head_before = latest_head(connection)
        leased = experiments.lease_experiment(
            connection,
            agent_id=body.agent_id,
            adapters=body.adapters,
            checkpoints=body.checkpoints,
        )
        checkpoint_needed = latest_head(connection) != head_before
        connection.commit()
    if checkpoint_needed:
        dispatch_ledger_checkpoint()
    if leased is None:
        return Response(status_code=204)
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
def agent_heartbeat(
    experiment_id: str,
    body: HeartbeatBody,
    owner: str | None = Depends(require_agent_token),
) -> dict[str, Any]:
    """Extend the lease and report whether cancel was requested."""
    deny_impersonation(owner, body.agent_id)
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
def agent_post_job(
    experiment_id: str,
    body: JobResultBody,
    owner: str | None = Depends(require_agent_token),
) -> dict[str, Any]:
    """Store one train-seed result JSON (idempotent on experiment/seed/attempt)."""
    with connect() as connection:
        agent_id = lease_holder(connection, experiment_id)
        deny_impersonation(owner, agent_id)
        stored = experiments.save_experiment_job(
            connection,
            experiment_id,
            train_seed=body.train_seed,
            attempt=body.attempt,
            result=body.result,
            agent_id=agent_id,
        )
        connection.commit()
    return stored


@router.post("/experiments/{experiment_id}/decisions", deprecated=True)
def agent_post_decision(
    experiment_id: str,
    body: DecisionBody,
    owner: str | None = Depends(require_agent_token),
) -> dict[str, Any]:
    logger.warning(
        "Deprecated /decisions call from %s for %s; update its agent bundle",
        owner or "an unbound token",
        experiment_id,
    )
    return {"experiment_id": experiment_id, "stored": False}


@router.post("/experiments/{experiment_id}/complete")
def agent_complete(
    experiment_id: str,
    body: CompleteBody,
    owner: str | None = Depends(require_agent_token),
) -> dict[str, Any]:
    """Mark the experiment terminal and clear the lease."""
    with connect() as connection:
        agent_id = lease_holder(connection, experiment_id)
        deny_impersonation(owner, agent_id)
        ok = experiments.complete_experiment(
            connection,
            experiment_id,
            status=body.status,
            stop_info=body.stop_info,
            agent_id=agent_id,
        )
        if not ok:
            raise HTTPException(status_code=409, detail="Experiment already finished.")
        connection.commit()
    dispatch_ledger_checkpoint()
    return {"experiment_id": experiment_id, "status": body.status}
