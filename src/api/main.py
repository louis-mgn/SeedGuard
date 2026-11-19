"""FastAPI application for running SeedGuard experiments.

Run with ``uvicorn src.api.main:app --reload`` or ``python -m src.api.main``.
"""

from __future__ import annotations

import importlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from src.stats.stability import summarize

from runner.run import load_adapter
from src.db import connect, get_jobs, list_specs, save_jobs, save_spec
from src.db.experiments import seed_matrix_jobs
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
from src.spec.schema import Spec


app = FastAPI(title="SeedGuard API", version="1.0.0")


class ExperimentRequest(BaseModel):
    config: str
    adaptive: bool = False
    min_seeds: int = Field(default=2, ge=1)
    max_seeds: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    stability_threshold: float = Field(default=0.05, ge=0)


ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"


def list_adapters() -> list[str]:
    """Looks at everything iin src/adapter and asks if theres a file called manifest.py, e.g. "dummy"."""
    return sorted(
        p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file()
    )


def load_manifest(name: str):
    """Returns the adapters manifest, give it a name e.g. "dummy" and it returns models, allowed settings and metrics
    Give it a name, e.g. "dummy". Raises ValueError if the adapter doesnt exist."""
    if name not in list_adapters():
        raise ValueError(f"Unknown adapter {name!r}. Available: {list_adapters()}")
    return importlib.import_module(f"src.adapters.{name}.manifest").MANIFEST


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
        return asdict(load_manifest(name))
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/specs/validate")
def check_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate an experiment specification without running it.

    Args:
            spec: Experiment specification as a JSON object.

    Returns:
            An object with ``valid`` set to true when the specification is valid.

    Raises:
            HTTPException: If the specification is invalid (422), with the validation
                    error in the response detail.
    """
    try:
        parsed = Spec.model_validate(spec)
        load_manifest(parsed.adapter).validate_spec(parsed)
    except ValueError as error:  # pydantic's ValidationError is a ValueError too
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"valid": True}


@app.post("/experiment/run")
def run_experiment(request: ExperimentRequest) -> dict[str, Any]:
    """Run an experiment and save its results, one row per training seed, in the database.

    Args:
            request: The experiment config as YAML text and optional adaptive
                    seed-stopping settings.

    Returns:
            The experiment id and the scheduler summary, including jobs and seeds run.

    Raises:
            HTTPException: If the configuration is invalid (422), adaptive seed
                    limits are inconsistent (422), or the database is not set up
                    or not reachable (503, checked before the run starts).
    """
    try:
        spec = Spec.model_validate(yaml.safe_load(request.config))
        adapter = load_adapter(spec.adapter)
        adapter.manifest.validate_spec(spec)
    except ValidationError as error:
        problems = [
            f"- `{'.'.join(str(part) for part in problem['loc']) or 'config'}`: {problem['msg']}"
            for problem in error.errors()
        ]
        raise HTTPException(
            status_code=422, detail="Invalid config:\n" + "\n".join(problems)
        ) from error
    except (ValueError, ImportError, yaml.YAMLError) as error:
        raise HTTPException(
            status_code=422, detail=f"Invalid config: {error}"
        ) from error

    stopping = None
    if request.adaptive:
        if request.max_seeds is not None and request.max_seeds < request.min_seeds:
            raise HTTPException(
                status_code=422,
                detail="max_seeds must be greater than or equal to min_seeds.",
            )
        stopping = StoppingConfig(
            min_seeds=request.min_seeds,
            max_seeds=request.max_seeds,
            batch_size=request.batch_size,
            stability_threshold=request.stability_threshold,
        )

    connect().close()

    summary = run_local_experiment(adapter, spec, stopping=stopping)

    with connect() as connection:
        spec_id, experiment = save_spec(connection, yaml.safe_load(request.config))
        save_jobs(connection, spec_id, list(summary["jobs"].values()))
    return {"experiment_id": experiment, **summary}


@app.get("/experiment")
def get_experiments() -> dict[str, list[str]]:
    """List the experiments saved in the database.

    Returns:
            An ``experiments`` array of experiment ids, e.g. ``dummy-linear-3fa9c1d2``.
    """
    with connect() as connection:
        return {"experiments": list_specs(connection)}


@app.get("/experiment/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    """Return an experiment's aggregate status and metric stability summaries.

    Completed job results are read from the database. Each metric summary is calculated over all available inference
    seed values across completed jobs. Stability uses the default relative
    standard-deviation threshold from :func:`src.stats.stability.summarize`.

    Args:
            experiment_id: Experiment id as listed by ``GET /experiment``.

    Returns:
            An object containing the experiment ``id``, aggregate ``status``
            (``not_started``, ``completed``, ``failed``, or ``in_progress``), and a
            ``stability`` mapping from metric names to ``mean``, ``std``, and
            ``stable`` values. If fewer than two values are available for a metric,
            ``std`` and ``stable`` are null.

    Raises:
            HTTPException: If the experiment does not exist (404), or the database
                    is not set up or not reachable (503).
    """
    with connect() as connection:
        jobs = get_jobs(connection, experiment_id)
    if jobs is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    statuses = [job.get("status") for job in jobs]
    if not statuses:
        status = "not_started"
    elif "failed" in statuses:
        status = "failed"
    elif all(job_status == "completed" for job_status in statuses):
        status = "completed"
    else:
        status = "in_progress"

    values_by_metric: dict[str, list[float]] = {}
    for job in jobs:
        if job.get("status") != "completed":
            continue
        metrics = job.get("metrics")
        if not isinstance(metrics, dict):
            continue
        for inference_metrics in metrics.values():
            if not isinstance(inference_metrics, dict):
                continue
            for metric, value in inference_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values_by_metric.setdefault(metric, []).append(float(value))

    stability: dict[str, dict[str, float | bool | None]] = {}
    for metric, values in sorted(values_by_metric.items()):
        if len(values) >= 2:
            summary = summarize(values)
            stability[metric] = {
                "mean": summary["mean"],
                "std": summary["std"],
                "stable": summary["stable"],
            }
        else:
            stability[metric] = {
                "mean": values[0] if values else None,
                "std": None,
                "stable": None,
            }

    return {"id": experiment_id, "status": status, "stability": stability}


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


# Option 2 routes (async queue + agent lease). Keeps all sync endpoints above unchanged.
from src.api.option2 import router as option2_router  # noqa: E402

app.include_router(option2_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
