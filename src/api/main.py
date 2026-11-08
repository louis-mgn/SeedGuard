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

from runner.run import load_adapter
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
from src.spec.schema import Spec


app = FastAPI(title="SeedGuard API", version="1.0.0")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


class ExperimentRequest(BaseModel):
	config_path: str = Field(
		default=str(DEFAULT_CONFIG),
		description="Path to the experiment YAML file.",
	)
	adaptive: bool = False
	min_seeds: int = Field(default=2, ge=1)
	max_seeds: int | None = Field(default=None, ge=1)
	batch_size: int = Field(default=2, ge=1)
	stability_threshold: float = Field(default=0.05, ge=0)


@app.get("/health")
def health() -> dict[str, str]:
	return {"status": "ok"}


ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"


def list_adapters() -> list[str]:
	"""Looks at everything iin src/adapter and asks if theres a file called manifest.py, e.g. "dummy"."""
	return sorted(p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file())


def load_manifest(name: str):
	"""Returns the adapters manifest, give it a name e.g. "dummy" and it returns models, allowed settings and metrics
	Give it a name, e.g. "dummy". Raises ValueError if the adapter doesnt exist."""
	if name not in list_adapters():
		raise ValueError(f"Unknown adapter {name!r}. Available: {list_adapters()}")
	return importlib.import_module(f"src.adapters.{name}.manifest").MANIFEST


@app.get("/adapters")
def get_adapters() -> dict[str, Any]:
	return {"adapters": list_adapters()}


@app.get("/adapters/{name}")
def get_adapter(name: str) -> dict[str, Any]:
	try:
		return asdict(load_manifest(name))
	except ValueError as error:
		raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/specs/validate")
def check_spec(spec: dict[str, Any]) -> dict[str, Any]:
	"""Say if a spec is valid, without running it. Always returns 200."""
	try:
		parsed = Spec.model_validate(spec)
		load_manifest(parsed.adapter).validate_spec(parsed)
	except ValueError as error:  # pydantic's ValidationError is a ValueError too
		return {"valid": False, "error": str(error)}
	return {"valid": True}


@app.post("/experiments")
def run_experiment(request: ExperimentRequest) -> dict[str, Any]:
	try:
		spec = Spec.from_yaml(request.config_path)
		adapter = load_adapter(spec.adapter)
		adapter.manifest.validate_spec(spec)
	except (ValidationError, ValueError, ImportError, yaml.YAMLError, FileNotFoundError) as error:
		raise HTTPException(status_code=422, detail=f"Invalid spec file: {error}") from error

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

	out_dir = Path("results") / Path(request.config_path).stem
	summary = run_local_experiment(adapter, spec, out_dir, stopping=stopping)
	return {"output_dir": str(out_dir), **summary}


if __name__ == "__main__":
	import uvicorn

	uvicorn.run(app, host="127.0.0.1", port=8000)
