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
from src.results import ExperimentResult

from runner.run import load_adapter
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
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
    summary = run_local_experiment(adapter, spec, out_dir, stopping=stopping)
    return {"output_dir": str(out_dir), **summary}


def _load(experiment_id: str) -> ExperimentResult:
    if Path(experiment_id).name != experiment_id:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    directory = RESULTS_DIR / experiment_id
    if directory.is_symlink() or not directory.is_dir():
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        return ExperimentResult.from_dir(directory)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500, detail=f"Could not read {experiment_id}: {error}"
        ) from error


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
    """Return the experiment result envelope: status, progress, matrix, stability."""
    return _load(experiment_id).as_dict()


@app.get("/experiments/{experiment_id}/jobs")
def get_experiment_jobs(experiment_id: str) -> dict[str, Any]:
    """Return the per-job result records for an experiment."""
    return {"experiment_id": experiment_id, "jobs": _load(experiment_id).jobs}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
