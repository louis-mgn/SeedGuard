"""DashboardAPI: the routes the dashboard calls (no token), adapters and experiments."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.api.shared import list_adapters, load_manifest
from src.db import agents as agents_db
from src.db import connect, experiments
from src.results import ExperimentResult
from src.spec import checkpoints
from src.spec.schema import Spec
from src.stats.dashboard import case_table, dashboard_stats, lead_vs_spread

router = APIRouter()


class ExperimentStatsBody(BaseModel):
    """Optional paper leads, per-seed baselines, and a metric filter."""

    leads: dict[str, float] | None = None
    baselines: dict[str, dict[str, float]] | None = None
    metrics: list[str] | None = None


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
def get_checkpoints(name: str, agent_id: str | None = None) -> dict[str, Any]:
    """Checkpoints an ``evaluate`` run can list: one agent's, or every online one's."""
    try:
        load_manifest(name)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    try:
        with connect() as connection:
            reported = agents_db.checkpoints_for(connection, name, agent_id=agent_id)
    except Exception:
        reported = []
    return {
        "adapter": name,
        "agent_id": agent_id,
        "checkpoints": reported or checkpoints.available(name),
    }


def require_known_agent(agent_id: str) -> None:
    try:
        with connect() as connection:
            known = {a["agent_id"] for a in agents_db.list_agents(connection)}
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error
    if agent_id not in known:
        raise HTTPException(status_code=404, detail=f"Unknown agent {agent_id!r}.")


@router.get("/agents")
def get_agents() -> dict[str, Any]:
    try:
        with connect() as connection:
            known = agents_db.list_agents(connection)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error
    return {"agents": known}


@router.post("/experiments", status_code=202)
def create_experiment(spec: Spec, agent_id: str | None = None) -> dict[str, Any]:
    """Queue an experiment, optionally pinned to one agent."""
    try:
        manifest = load_manifest(spec.adapter)
        manifest.validate_spec(spec)
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail=f"Invalid config: {error}"
        ) from error

    if agent_id:
        require_known_agent(agent_id)

    try:
        with connect() as connection:
            created = experiments.create_experiment(
                connection,
                spec.model_dump(exclude_unset=True),
                stopping=manifest.stopping,
                resources=manifest.resources,
                target_agent=agent_id,
            )
            connection.commit()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error

    return {
        "experiment_id": created["experiment_id"],
        "status": "queued",
        "target_agent": agent_id,
    }


@router.get("/experiments")
def list_experiments() -> dict[str, Any]:
    """Lightweight list (id / status / created_at) for dashboards and smoke checks."""
    with connect() as connection:
        return {"experiments": experiments.list_experiments(connection)}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    """Full experiment detail including posted jobs."""
    with connect() as connection:
        detail = experiments.get_experiment(connection, experiment_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        jobs = experiments.list_experiment_jobs(connection, experiment_id)

    seeds = detail["spec"]["seeds"].get("train") or detail["spec"]["checkpoints"]
    total = min((detail["stopping"] or {}).get("max_seeds") or len(seeds), len(seeds))
    summary = ExperimentResult.from_detail(
        {**detail, "jobs": jobs, "progress": {"total": total}}
    ).as_dict()
    return {**detail, **summary, "jobs": jobs}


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


def _experiment_result(experiment_id: str) -> ExperimentResult:
    """Load jobs from the DB and wrap them as ``ExperimentResult``."""
    with connect() as connection:
        detail = experiments.get_experiment(connection, experiment_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        jobs = experiments.list_experiment_jobs(connection, experiment_id)
    return ExperimentResult.from_detail({**detail, "jobs": jobs})


@router.post("/experiments/{experiment_id}/stats/case-table")
def post_case_table(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Seed score table ready for the dashboard case-study view."""
    result = _experiment_result(experiment_id)
    return case_table(result, leads=body.leads, metrics=body.metrics)


@router.post("/experiments/{experiment_id}/stats/lead-vs-spread")
def post_lead_vs_spread(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Paired bar-chart series: claimed lead (or mean) vs seed spread."""
    result = _experiment_result(experiment_id)
    return lead_vs_spread(
        result, leads=body.leads, baselines=body.baselines, metrics=body.metrics
    )


@router.post("/experiments/{experiment_id}/stats")
def post_dashboard_stats(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Bundle case-table + lead-vs-spread + stability for one experiment."""
    result = _experiment_result(experiment_id)
    return dashboard_stats(
        result,
        leads=body.leads,
        baselines=body.baselines,
        metrics=body.metrics,
    )
