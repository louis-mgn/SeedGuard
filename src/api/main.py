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
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
from src.spec import checkpoints
from src.spec.schema import Spec


app = FastAPI(title="SeedGuard API", version="1.0.0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


class ExperimentRequest(BaseModel):
    config: str
    name: str | None = None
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


class SpecText(BaseModel):
    config: str


@app.post("/specs/parse")
def parse_spec(request: SpecText) -> dict[str, Any]:
    """Validate uploaded YAML and return the spec the dashboard form should show."""
    try:
        spec = Spec.from_text(request.config)
        load_manifest(spec.adapter).validate_spec(spec)
    except (ValueError, yaml.YAMLError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"valid": True, "spec": spec.model_dump()}


@app.get("/adapters/{name}/checkpoints")
def get_checkpoints(name: str) -> dict[str, Any]:
    """Trained checkpoints an ``evaluate`` run can list, for this adapter."""
    try:
        load_manifest(name)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"adapter": name, "checkpoints": checkpoints.available(name)}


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
        spec = Spec.from_text(request.config)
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
    summary = run_local_experiment(adapter, spec, out_dir, stopping=stopping)
    return {"output_dir": str(out_dir), **summary}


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
