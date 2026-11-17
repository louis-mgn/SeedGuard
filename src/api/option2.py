"""Option 2 API routes: async experiment create + agent lease/result path.

Mounted alongside the existing sync ``/experiment/run`` routes. Does not replace them.
"""

from __future__ import annotations

import importlib
import os
import secrets
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field, ValidationError

from src.db import connect
from src.db import experiments as exp_db
from src.spec.schema import Spec

router = APIRouter(tags=["option2"])
ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"


def _load_manifest(name: str):
    available = sorted(
        p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file()
    )
    if name not in available:
        raise ValueError(f"Unknown adapter {name!r}. Available: {available}")
    return importlib.import_module(f"src.adapters.{name}.manifest").MANIFEST


class StoppingBody(BaseModel):
    metric: str | None = None
    min_seeds: int = Field(default=3, ge=1)
    max_seeds: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    stability_threshold: float = Field(default=0.05, ge=0)


class CreateExperimentBody(BaseModel):
    """YAML text or already-parsed JSON object in ``config``."""

    config: str | dict[str, Any]
    stopping: StoppingBody | None = None
    resources: dict[str, Any] | None = None


class LeaseBody(BaseModel):
    agent_id: str = Field(min_length=1)
    adapters: list[str] = Field(default_factory=list)


class HeartbeatBody(BaseModel):
    agent_id: str = Field(min_length=1)


class JobResultBody(BaseModel):
    train_seed: int
    attempt: int = Field(default=1, ge=1)
    result: dict[str, Any]


class DecisionBody(BaseModel):
    payload: dict[str, Any]


class CompleteBody(BaseModel):
    status: str = Field(pattern="^(completed|failed|cancelled)$")
    stop_info: dict[str, Any] | None = None


def _parse_config(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError("config must be a YAML/JSON object")
    return loaded


def require_agent_token(
    authorization: str | None = Header(default=None),
) -> None:
    expected = os.environ.get("SEEDGUARD_AGENT_TOKEN", "")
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


@router.post("/experiments", status_code=202)
def create_experiment(body: CreateExperimentBody) -> dict[str, Any]:
    """Queue an experiment for the cluster agent (does not train inline)."""
    try:
        config = _parse_config(body.config)
        parsed = Spec.model_validate(config)
        _load_manifest(parsed.adapter).validate_spec(parsed)
    except ValidationError as error:
        problems = [
            f"- `{'.'.join(str(part) for part in problem['loc']) or 'config'}`: {problem['msg']}"
            for problem in error.errors()
        ]
        raise HTTPException(
            status_code=422, detail="Invalid config:\n" + "\n".join(problems)
        ) from error
    except (ValueError, yaml.YAMLError) as error:
        raise HTTPException(status_code=422, detail=f"Invalid config: {error}") from error

    stopping = body.stopping.model_dump(exclude_none=True) if body.stopping else None
    if stopping and stopping.get("max_seeds") is not None:
        if stopping["max_seeds"] < stopping["min_seeds"]:
            raise HTTPException(
                status_code=422,
                detail="max_seeds must be greater than or equal to min_seeds.",
            )

    try:
        with connect() as connection:
            created = exp_db.create_experiment(
                connection,
                config,
                stopping=stopping,
                resources=body.resources,
            )
            connection.commit()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error

    return {"experiment_id": created["experiment_id"], "status": "queued"}


@router.get("/experiments")
def list_experiments() -> dict[str, Any]:
    with connect() as connection:
        return {"experiments": exp_db.list_option2_experiments(connection)}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    with connect() as connection:
        detail = exp_db.get_experiment(connection, experiment_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        decisions = []
        with connection.cursor() as cursor:
            cursor.execute(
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
        jobs = exp_db.list_experiment_jobs(connection, experiment_id)
    return {**detail, "decisions": decisions, "jobs": jobs}


@router.post("/experiments/{experiment_id}/cancel")
def cancel_experiment(experiment_id: str) -> dict[str, Any]:
    with connect() as connection:
        ok = exp_db.request_cancel(connection, experiment_id)
        if not ok:
            # Still 404 if unknown
            if exp_db.get_experiment(connection, experiment_id) is None:
                raise HTTPException(status_code=404, detail="Experiment not found.")
            raise HTTPException(
                status_code=409, detail="Experiment is not cancellable."
            )
        connection.commit()
    return {"experiment_id": experiment_id, "cancel_requested": True}


@router.post("/agent/experiments/lease", response_model=None)
def agent_lease(
    body: LeaseBody,
    authorization: str | None = Header(default=None),
):
    require_agent_token(authorization)
    with connect() as connection:
        leased = exp_db.lease_experiment(
            connection, agent_id=body.agent_id, adapters=body.adapters
        )
        if leased is None:
            connection.commit()
            return Response(status_code=204)
        connection.commit()
    return leased


@router.post("/agent/experiments/{experiment_id}/heartbeat")
def agent_heartbeat(
    experiment_id: str,
    body: HeartbeatBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_agent_token(authorization)
    with connect() as connection:
        result = exp_db.heartbeat_experiment(
            connection, experiment_id, agent_id=body.agent_id
        )
        if result is None:
            raise HTTPException(
                status_code=409,
                detail="No active lease for this agent on that experiment.",
            )
        connection.commit()
    return result


@router.post("/agent/experiments/{experiment_id}/jobs")
def agent_post_job(
    experiment_id: str,
    body: JobResultBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_agent_token(authorization)
    with connect() as connection:
        if exp_db.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        stored = exp_db.save_experiment_job(
            connection,
            experiment_id,
            train_seed=body.train_seed,
            attempt=body.attempt,
            result=body.result,
        )
        connection.commit()
    return stored


@router.post("/agent/experiments/{experiment_id}/decisions")
def agent_post_decision(
    experiment_id: str,
    body: DecisionBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_agent_token(authorization)
    with connect() as connection:
        if exp_db.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        saved = exp_db.save_decision(connection, experiment_id, body.payload)
        connection.commit()
    return saved


@router.post("/agent/experiments/{experiment_id}/complete")
def agent_complete(
    experiment_id: str,
    body: CompleteBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_agent_token(authorization)
    with connect() as connection:
        if exp_db.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        ok = exp_db.complete_experiment(
            connection,
            experiment_id,
            status=body.status,
            stop_info=body.stop_info,
        )
        if not ok:
            raise HTTPException(
                status_code=409, detail="Experiment already finished."
            )
        connection.commit()
    return {"experiment_id": experiment_id, "status": body.status}
