"""FastAPI application for running SeedGuard experiments.

Run with ``uvicorn src.api.main:app --reload`` or ``python -m src.api.main``.

API routes: async experiment create + agent lease/result path.

Mounted alongside the existing sync ``/experiment/run`` routes (see
``src/api/main.py``). This module is the *control plane* for Option 2:

Public (no agent token)
  POST   /experiments              — queue a YAML/JSON experiment (202)
  GET    /experiments              — list recent experiments
  GET    /experiments/{id}         — status, jobs, decisions
  POST   /experiments/{id}/cancel  — set cancel_requested for the agent
  POST   /experiments/{id}/stats                 — case table + lead/spread + stability
  POST   /experiments/{id}/stats/case-table      — seed score table for the dashboard
  POST   /experiments/{id}/stats/lead-vs-spread  — paired bar-chart series

Agent-only (Bearer ``SEEDGUARD_AGENT_TOKEN``)
  POST /agent/experiments/lease
  POST /agent/experiments/{id}/heartbeat
  POST /agent/experiments/{id}/jobs
  POST /agent/experiments/{id}/decisions
  POST /agent/experiments/{id}/complete

Training never runs here; the login-node agent does that.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from fastapi import Header, HTTPException, Response
from pydantic import BaseModel, Field, ValidationError

from src.db import connect
from src.db import experiments
from src.results import ExperimentResult
from src.spec import checkpoints
from src.spec.schema import Spec
from src.stats.dashboard import case_table, dashboard_stats, lead_vs_spread

import importlib
from dataclasses import asdict

from fastapi import FastAPI

from src.db import get_jobs
from src.db.experiments import seed_matrix_jobs


app = FastAPI(title="SeedGuard API", version="1.0.0")

ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
# Load once at import so local uvicorn picks up .env without shell export.
_ = load_dotenv(_ENV_FILE)


class ExperimentRequest(BaseModel):
    config: str
    adaptive: bool = False
    min_seeds: int = Field(default=2, ge=1)
    max_seeds: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    stability_threshold: float = Field(default=0.05, ge=0)


class CreateExperimentBody(BaseModel):
    """YAML text or already-parsed JSON object in ``config``.

    ``stopping`` here overrides a ``stopping:`` block inside the YAML.
    """

    config: str | dict[str, Any]


class LeaseBody(BaseModel):
    agent_id: str = Field(min_length=1)
    adapters: list[str] = Field(default_factory=list)  # empty = any adapter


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


class ExperimentStatsBody(BaseModel):
    """Optional paper/baseline leads and metric filter for dashboard charts.

    ``leads`` maps metric name → claimed gain over a baseline (e.g. ECR
    lead over UniCRS). When omitted, the bar chart uses mean vs spread.
    """

    leads: dict[str, float] | None = None
    metrics: list[str] | None = None


ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"


def list_adapters() -> list[str]:
    """Looks at everything iin src/adapter and asks if theres a file called manifest.py, e.g. "dummy"."""
    return sorted(
        p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file()
    )


@app.get("/adapters")
def get_adapters() -> dict[str, Any]:
    """List adapter identifiers available in the project.

    Returns:
            An ``adapters`` array of adapter names.
    """
    return {"adapters": list_adapters()}


@app.get("/adapters/{name}")
def get_adapter(name: str) -> dict[str, Any]:
    """Return the manifest describing an adapter.

    Args:
            name: Adapter identifier, matching a directory under ``src/adapters``.

    Returns:
            The adapter manifest, including its supported models, settings, and metrics.

    Raises:
            HTTPException: If no adapter with this name is available (404).
    """
    try:
        return asdict(_load_manifest(name))
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/adapters/{name}/checkpoints")
def get_checkpoints(name: str) -> dict[str, Any]:
    """Trained checkpoints an ``evaluate`` run can list, for this adapter."""
    try:
        _load_manifest(name)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"adapter": name, "checkpoints": checkpoints.available(name)}


@app.get("/experiments/{experiment_id}/jobs")
def get_experiment_jobs(experiment_id: str) -> dict[str, Any]:
    """Return the per-training-seed result records for an experiment.

    Args:
            experiment_id: Experiment id as listed by ``GET /experiment``.

    Returns:
            An object containing ``experiment_id`` and a ``jobs`` array, ordered by
            training seed.

    Raises:
            HTTPException: If the experiment does not exist (404), or the database
                    is not set up or not reachable (503).
    """
    with connect() as connection:
        jobs = get_jobs(connection, experiment_id)
        if jobs is None:
            # Not a legacy sync-run id: try the Option 2 queue (experiment_jobs).
            jobs = seed_matrix_jobs(connection, experiment_id)
    if jobs is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return {"experiment_id": experiment_id, "jobs": jobs}


def _load_manifest(name: str):
    """Import ``src.adapters.<name>.manifest.MANIFEST`` without loading the executor."""
    available = sorted(
        p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file()
    )
    if name not in available:
        raise ValueError(f"Unknown adapter {name!r}. Available: {available}")
    return importlib.import_module(f"src.adapters.{name}.manifest").MANIFEST


def _parse_config(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Normalize client payloads into a plain Spec dict.

    Accepts a YAML string or a dict. PowerShell ``ConvertTo-Json`` sometimes
    wraps ``Get-Content`` as an object with ``value`` / ``PS*`` keys — unwrap that.
    """
    if isinstance(raw, dict):
        # PowerShell ConvertTo-Json sometimes wraps a file as an object with PS* keys.
        if "adapter" not in raw and "value" in raw and isinstance(raw["value"], str):
            loaded = yaml.safe_load(raw["value"])
        else:
            loaded = {
                key: value
                for key, value in raw.items()
                if not str(key).startswith("PS") and key not in {"value", "ReadCount"}
            }
            if "adapter" not in loaded and isinstance(raw.get("value"), str):
                loaded = yaml.safe_load(raw["value"])
        if not isinstance(loaded, dict):
            raise ValueError("config must be a YAML/JSON object")
        return loaded
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError("config must be a YAML/JSON object")
    return loaded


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


@app.post("/experiments", status_code=202)
def create_experiment(body: CreateExperimentBody) -> dict[str, Any]:
    """Queue an experiment for the cluster agent (does not train inline)."""
    try:
        # TODO remove later when made into a form
        config = _parse_config(body.config)
        parsed = Spec.model_validate(config)
        manifest = _load_manifest(parsed.adapter)
        manifest.validate_spec(parsed)
    except ValidationError as error:
        problems = [
            f"- `{'.'.join(str(part) for part in problem['loc']) or 'config'}`: {problem['msg']}"
            for problem in error.errors()
        ]
        raise HTTPException(
            status_code=422, detail="Invalid config:\n" + "\n".join(problems)
        ) from error
    except (ValueError, yaml.YAMLError) as error:
        raise HTTPException(
            status_code=422, detail=f"Invalid config: {error}"
        ) from error

    try:
        with connect() as connection:
            created = experiments.create_experiment(
                connection,
                config,
                stopping=manifest.stopping,
                resources=manifest.resources,
            )
            connection.commit()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {error}"
        ) from error

    return {"experiment_id": created["experiment_id"], "status": "queued"}


@app.get("/experiments")
def list_experiments() -> dict[str, Any]:
    """Lightweight list (id / status / created_at) for dashboards and smoke checks."""
    with connect() as connection:
        return {"experiments": experiments.list_experiments(connection)}


@app.get("/experiments/{experiment_id}")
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


@app.post("/experiments/{experiment_id}/cancel")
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


@app.post("/experiments/{experiment_id}/stats/case-table")
def post_case_table(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Seed score table ready for the dashboard case-study view."""
    result = _experiment_result(experiment_id)
    return case_table(result, leads=body.leads, metrics=body.metrics)


@app.post("/experiments/{experiment_id}/stats/lead-vs-spread")
def post_lead_vs_spread(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Paired bar-chart series: claimed lead (or mean) vs seed spread."""
    result = _experiment_result(experiment_id)
    return lead_vs_spread(result, leads=body.leads, metrics=body.metrics)


@app.post("/experiments/{experiment_id}/stats")
def post_dashboard_stats(
    experiment_id: str, body: ExperimentStatsBody = ExperimentStatsBody()
) -> dict[str, Any]:
    """Bundle case-table + lead-vs-spread + stability for one experiment."""
    result = _experiment_result(experiment_id)
    return dashboard_stats(result, leads=body.leads, metrics=body.metrics)


@app.post("/agent/experiments/lease", response_model=None)
def agent_lease(
    body: LeaseBody,
    authorization: str | None = Header(default=None),
):
    """Claim the oldest matching queued experiment, or 204 if the queue is empty."""
    require_agent_token(authorization)
    with connect() as connection:
        leased = experiments.lease_experiment(
            connection, agent_id=body.agent_id, adapters=body.adapters
        )
        if leased is None:
            connection.commit()
            return Response(status_code=204)
        connection.commit()
    try:
        defaults = _load_manifest(leased["adapter"]).resources
    except ValueError:
        defaults = {}
    leased["resources"] = {**defaults, **(leased.get("resources") or {})}
    return leased


@app.post("/agent/experiments/{experiment_id}/heartbeat")
def agent_heartbeat(
    experiment_id: str,
    body: HeartbeatBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Extend the lease and report whether cancel was requested."""
    require_agent_token(authorization)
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


@app.post("/agent/experiments/{experiment_id}/jobs")
def agent_post_job(
    experiment_id: str,
    body: JobResultBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Store one train-seed result JSON (idempotent on experiment/seed/attempt)."""
    require_agent_token(authorization)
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


@app.post("/agent/experiments/{experiment_id}/decisions")
def agent_post_decision(
    experiment_id: str,
    body: DecisionBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Append one ``decide()`` payload for auditing / resume."""
    require_agent_token(authorization)
    with connect() as connection:
        if experiments.get_experiment(connection, experiment_id) is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        saved = experiments.save_decision(connection, experiment_id, body.payload)
        connection.commit()
    return saved


@app.post("/agent/experiments/{experiment_id}/complete")
def agent_complete(
    experiment_id: str,
    body: CompleteBody,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Mark the experiment terminal and clear the lease."""
    require_agent_token(authorization)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
