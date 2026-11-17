"""FastAPI application for running SeedGuard experiments.

Run with ``uvicorn src.api.main:app --reload`` or ``python -m src.api.main``.
"""

from __future__ import annotations

import importlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from src.stats.stability import summarize

from runner.run import load_adapter
from src.scheduler.backends.cluster import (
    lease_job,
    start_cluster_experiment,
    submit_agent_result,
)
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
from src.spec.schema import Spec


app = FastAPI(title="SeedGuard API", version="1.0.0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


class ExperimentRequest(BaseModel):
    config: str
    name: str | None = None
    backend: str = "local"  # "local" | "cluster"
    adaptive: bool = False
    min_seeds: int = Field(default=2, ge=1)
    max_seeds: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    stability_threshold: float = Field(default=0.05, ge=0)


class AgentJobResult(BaseModel):
    job_id: str | None = None
    slurm_job_id: str | None = None
    state: str | None = None
    workdir: str | None = None
    mode: str | None = None
    status: str
    artifacts: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    checkpoint_path: str | None = None
    infer_seed: int | None = None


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
    """Run an experiment and save one result file per training seed.

    Args:
            request: The experiment config as YAML text, an optional results name and
                    optional adaptive seed-stopping settings.

    Returns:
            The output directory and scheduler summary, including jobs and seeds run.

    Raises:
            HTTPException: If the configuration is invalid (422), or adaptive seed
                    limits are inconsistent (422).
    """
    try:
        spec = Spec.model_validate(yaml.safe_load(request.config))
        adapter = load_adapter(spec.adapter)
        adapter.manifest.validate_spec(spec)
    except (
        ValidationError,
        ValueError,
        ImportError,
        yaml.YAMLError,
    ) as error:
        raise HTTPException(
            status_code=422, detail=f"Invalid spec file: {error}"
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

    name = re.sub(r"[^\w. -]", "_", request.name or "").strip(". ") or "experiment"
    out_dir = Path("results") / name
    backend = (request.backend or "local").lower()
    if backend == "local":
        summary = run_local_experiment(adapter, spec, out_dir, stopping=stopping)
        return {"output_dir": str(out_dir), "backend": "local", **summary}
    if backend in {"cluster", "slurm"}:
        if stopping is not None:
            raise HTTPException(
                status_code=422,
                detail="Adaptive stopping is not supported for the cluster backend yet.",
            )
        summary = start_cluster_experiment(adapter, spec, out_dir, experiment_id=name)
        return summary
    raise HTTPException(
        status_code=422,
        detail=f"Unknown backend {request.backend!r}. Use 'local' or 'cluster'.",
    )


@app.post("/agent/jobs/lease")
def agent_lease_job(_body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lease the next pending cluster job for the Slurm transport agent.

    Returns an empty object when the queue is empty (agent keeps polling).
    """
    job = lease_job()
    return job or {}


@app.post("/agent/jobs/{job_id}/result")
def agent_submit_result(job_id: str, result: AgentJobResult) -> dict[str, Any]:
    """Accept an agent upload, score via the adapter, and orchestrate train→eval."""
    payload = result.model_dump()
    payload["job_id"] = job_id
    try:
        return submit_agent_result(job_id, payload)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/experiment")
def get_experiments() -> dict[str, list[str]]:
    """List experiment result directories.

    Returns:
            An ``experiments`` array containing the names of directories under the
            results directory. Returns an empty array if the results directory does
            not exist.
    """
    experiments = (
        sorted(path.name for path in RESULTS_DIR.iterdir() if path.is_dir())
        if RESULTS_DIR.is_dir()
        else []
    )
    return {"experiments": experiments}


@app.get("/experiment/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    """Return an experiment's aggregate status and metric stability summaries.

    Completed job results are read from ``seed*.json`` files in the experiment
    directory. Each metric summary is calculated over all available inference
    seed values across completed jobs. Stability uses the default relative
    standard-deviation threshold from :func:`src.stats.stability.summarize`.

    Args:
            experiment_id: Name of an experiment directory under the results directory.

    Returns:
            An object containing the experiment ``id``, aggregate ``status``
            (``not_started``, ``completed``, ``failed``, or ``in_progress``), and a
            ``stability`` mapping from metric names to ``mean``, ``std``, and
            ``stable`` values. If fewer than two values are available for a metric,
            ``std`` and ``stable`` are null.

    Raises:
            HTTPException: If the experiment does not exist (404), or a result file
                    cannot be read or does not contain a JSON object (500).
    """
    if experiment_id in {".", ".."} or Path(experiment_id).name != experiment_id:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    experiment_dir = RESULTS_DIR / experiment_id
    if not experiment_dir.is_dir():
        raise HTTPException(status_code=404, detail="Experiment not found.")

    jobs = []
    for result_file in sorted(experiment_dir.glob("seed*.json")):
        try:
            with result_file.open() as file:
                job = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read experiment result {result_file.name}: {error}",
            ) from error
        if not isinstance(job, dict):
            raise HTTPException(
                status_code=500,
                detail=f"Experiment result {result_file.name} must contain a JSON object.",
            )
        jobs.append(job)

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
            experiment_id: Name of an experiment directory under the results directory.

    Returns:
            An object containing ``experiment_id`` and a ``jobs`` array. Jobs are
            loaded from the matching ``seed*.json`` files in sorted filename order.

    Raises:
            HTTPException: If the experiment does not exist (404), or a result file
                    cannot be read or does not contain a JSON object (500).
    """
    if experiment_id in {".", ".."} or Path(experiment_id).name != experiment_id:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    experiment_dir = RESULTS_DIR / experiment_id
    if experiment_dir.is_symlink() or not experiment_dir.is_dir():
        raise HTTPException(status_code=404, detail="Experiment not found.")

    jobs = []
    for result_file in sorted(experiment_dir.glob("seed*.json")):
        try:
            with result_file.open() as file:
                job = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read experiment result {result_file.name}: {error}",
            ) from error
        if not isinstance(job, dict):
            raise HTTPException(
                status_code=500,
                detail=f"Experiment result {result_file.name} must contain a JSON object.",
            )
        jobs.append(job)

    return {"experiment_id": experiment_id, "jobs": jobs}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
