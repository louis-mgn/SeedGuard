"""SeedGuard adapter that runs its packaged DistilBERT script as a subprocess."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import uuid
from pathlib import Path
from typing import Any

from src.adapters.base import Adapter, TrainResult
from src.adapters.distilbert.manifest import MANIFEST
from src.spec.checkpoints import ROOT as ARTIFACT_ROOT
from src.spec.schema import Spec

ARTIFACT_DIR = ARTIFACT_ROOT / MANIFEST.name
RUNS_ROOT = Path(
    os.environ.get(
        "SEEDGUARD_DISTILBERT_RUNS",
        ARTIFACT_ROOT.parent / "distilbert-runs",
    )
)
DISTILBERT_SCRIPT = Path(
    os.environ.get("DISTILBERT_SCRIPT", Path(__file__).with_name("train_infer.py"))
).resolve()
DISTILBERT_PYTHON = os.environ.get("DISTILBERT_PYTHON", "python")


def train_config_hash(spec: Spec) -> str:
    """Hash the experiment fields that affect training and its data."""
    payload = {
        "backbone": spec.backbone,
        "dataset": spec.dataset,
        "hyperparameters": spec.hyperparameters,
        "split": spec.seeds.split,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def run_distilbert(
    args: list[str],
    log: Path,
    *,
    cwd: Path,
    env_extra: dict[str, str] | None = None,
) -> None:
    """Run the external DistilBERT script and keep its output in a log."""
    env = {**os.environ, **(env_extra or {})}
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)

    try:
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(
                [DISTILBERT_PYTHON, str(DISTILBERT_SCRIPT), *args],
                cwd=cwd,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
    except OSError as error:
        raise RuntimeError(
            f"Could not start DistilBERT script {DISTILBERT_SCRIPT}; see {log}: {error}"
        ) from error

    if result.returncode != 0:
        tail = "\n".join(
            log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        )
        raise RuntimeError(
            f"DistilBERT script exited with {result.returncode}; log {log}:\n{tail}"
        )


def _job_dir(kind: str, tag: str) -> Path:
    run_dir = RUNS_ROOT / kind / f"{tag}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_spec(spec: Spec, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(spec.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )


def _read_result(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"DistilBERT script did not write valid JSON to {path}"
        ) from error
    if not isinstance(result, dict):
        raise RuntimeError(f"DistilBERT script result must be a JSON object: {path}")
    return result


class DistilBertAdapter(Adapter):
    """ECR-style subprocess adapter for DistilBERT."""

    manifest = MANIFEST

    def _train(self, lib_cfg, spec, train_seed, split_seed, on_epoch):
        # Training is a separate process, so it cannot use SeedGuard's live
        # per-epoch callback. As with ECR, the wrapped program owns that loop.
        del lib_cfg, on_epoch
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        run_dir = _job_dir(
            "train",
            f"{train_config_hash(spec)}_seed{train_seed}",
        )
        spec_path = run_dir / "spec.json"
        result_path = run_dir / "train-result.json"
        _write_spec(spec, spec_path)

        run_distilbert(
            [
                "train",
                "--spec",
                str(spec_path),
                "--train-seed",
                str(train_seed),
                "--split-seed",
                str(split_seed),
                "--checkpoint-root",
                str(ARTIFACT_DIR),
                "--result",
                str(result_path),
            ],
            run_dir / "train.log",
            cwd=DISTILBERT_SCRIPT.parent,
        )
        result = _read_result(result_path)

        checkpoint_path = Path(result["checkpoint_path"]).resolve()
        artifact_root = ARTIFACT_DIR.resolve()
        if (
            not checkpoint_path.is_relative_to(artifact_root)
            or not checkpoint_path.is_dir()
        ):
            raise RuntimeError(
                "DistilBERT script returned a checkpoint outside the artifact "
                f"directory or one that does not exist: {checkpoint_path}"
            )
        return TrainResult(
            str(checkpoint_path),
            str(result["checkpoint_hash"]),
            str(result["split_hash"]),
            split_seed,
            spec,
            list(result.get("learning_curve", [])),
            bool(result.get("stopped_early", False)),
        )

    def load(self, spec: Spec, checkpoint: str) -> TrainResult:
        """Resolve a checkpoint ID reported by the agent into its artifact path."""
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        candidate = Path(checkpoint)
        if not candidate.is_absolute():
            candidate = ARTIFACT_DIR / candidate / "model"
        checkpoint_path = candidate.resolve()
        if not checkpoint_path.is_relative_to(ARTIFACT_DIR.resolve()):
            raise ValueError(f"Checkpoint must be inside {ARTIFACT_DIR.resolve()}")
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(
                f"DistilBERT checkpoint not found: {checkpoint_path}"
            )

        # New checkpoints can carry the exact training split hash. Older or
        # externally-created checkpoints still load, but have no split hash.
        metadata_path = checkpoint_path / "seedguard.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        return TrainResult(
            str(checkpoint_path),
            str(metadata.get("checkpoint_hash", checkpoint_path.name)),
            str(metadata.get("split_hash", "")),
            spec.seeds.split,
            spec,
        )

    def _evaluate(
        self, result: TrainResult, infer_seed: int, metrics: list[str]
    ) -> dict:
        RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        run_dir = _job_dir(
            "evaluate",
            f"{result.checkpoint_hash}_infer{infer_seed}",
        )
        spec_path = run_dir / "spec.json"
        result_path = run_dir / "eval-result.json"
        _write_spec(result.spec, spec_path)

        run_distilbert(
            [
                "infer",
                "--spec",
                str(spec_path),
                "--checkpoint",
                result.checkpoint_path,
                "--infer-seed",
                str(infer_seed),
                "--metrics",
                json.dumps(metrics),
                "--result",
                str(result_path),
            ],
            run_dir / f"infer_{infer_seed}.log",
            cwd=DISTILBERT_SCRIPT.parent,
        )
        output = _read_result(result_path)
        returned_metrics = output.get("metrics")
        if not isinstance(returned_metrics, dict):
            raise RuntimeError("DistilBERT script result is missing its metrics object")
        missing = set(metrics) - returned_metrics.keys()
        if missing:
            raise RuntimeError(
                f"DistilBERT script omitted requested metrics: {sorted(missing)}"
            )
        return {metric: float(returned_metrics[metric]) for metric in metrics}

    def fingerprint(self) -> dict:
        """Return model/runtime provenance with each job result."""
        from importlib.metadata import version

        return {
            "adapter": MANIFEST.name,
            "model": MANIFEST.backbones["distilbert"]["library_model"],
            "dataset": "nyu-mll/glue:sst2",
            "python": platform.python_version(),
            "torch": version("torch"),
            "transformers": version("transformers"),
            "datasets": version("datasets"),
            "scikit_learn": version("scikit-learn"),
            "distilbert_script": str(DISTILBERT_SCRIPT),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }


ADAPTER = DistilBertAdapter
