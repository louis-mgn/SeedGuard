"""DashboardAPI: the routes the dashboard calls (no token), adapters and experiments."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException

from src.api.shared import agent_checkpoints, list_adapters, load_manifest
from src.db import connect, experiments
from src.results import ExperimentResult
from src.spec import checkpoints
from src.spec.schema import Spec

router = APIRouter()


@router.get("/adapters")
def get_adapters() -> dict[str, Any]:
    """List adapter identifiers available in the project."""
    return {"adapters": list_adapters()}


@router.get("/adapters/{name}")
def get_adapter(name: str) -> dict[str, Any]:
    """Return the manifest describing an adapter."""
    try:
        return asdict(load_manifest(name))
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/adapters/{name}/checkpoints")
def get_checkpoints(name: str) -> dict[str, Any]:
    """Trained checkpoints an ``evaluate`` run can list, for this adapter."""
    try:
        load_manifest(name)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    reported = agent_checkpoints.get(name)
    return {"adapter": name, "checkpoints": reported or checkpoints.available(name)}


@router.post("/experiments", status_code=202)
def create_experiment(spec: Spec) -> dict[str, Any]:
    """Queue an experiment for the cluster agent (does not train inline)."""
    try:
        manifest = load_manifest(spec.adapter)
        manifest.validate_spec(spec)
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail=f"Invalid config: {error}"
        ) from error

    try:
        with connect() as connection:
            created = experiments.create_experiment(
                connection,
                spec.model_dump(exclude_unset=True),
                stopping=manifest.stopping,
                resources=manifest.resources,
            )
            connection.commit()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error

    return {"experiment_id": created["experiment_id"], "status": "queued"}


@router.get("/experiments")
def list_experiments() -> dict[str, Any]:
    """Lightweight list (id / status / created_at) for dashboards and smoke checks."""
    with connect() as connection:
        return {"experiments": experiments.list_experiments(connection)}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    """Full experiment detail including posted jobs and decide() audit trail."""
    with connect() as connection:
        detail = experiments.get_experiment(connection, experiment_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        decisions = experiments.get_decisions(connection, experiment_id)
        jobs = experiments.list_experiment_jobs(connection, experiment_id)

    seeds = detail["spec"]["seeds"].get("train") or detail["spec"]["checkpoints"]
    total = min((detail["stopping"] or {}).get("max_seeds") or len(seeds), len(seeds))
    summary = ExperimentResult.from_detail(
        {**detail, "jobs": jobs, "progress": {"total": total}}
    ).as_dict()
    return {**detail, **summary, "decisions": decisions, "jobs": jobs}


@router.post("/experiments/{experiment_id}/cancel")
def cancel_experiment(experiment_id: str) -> dict[str, Any]:
    """Ask the holding agent to stop (checked on the next heartbeat)."""
    with connect() as connection:
        ok = experiments.request_cancel(connection, experiment_id)
        if not ok:
            # Still 404 if unknown
            if experiments.get_experiment(connection, experiment_id) is None:
                raise HTTPException(status_code=404, detail="Experiment not found.")
            raise HTTPException(
                status_code=409, detail="Experiment is not cancellable."
            )
        connection.commit()
    return {"experiment_id": experiment_id, "cancel_requested": True}
