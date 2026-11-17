"""
Job runner: ONE job = ONE training seed + all its inference seeds.

This file does not loop over train seeds, does not print a seed matrix and does
not decide where results are saved: that is the job of whoever launches jobs
(run_local.py today, the scheduler later).

Local path: ``run_job`` calls the adapter directly.
Cluster path: ``build_cluster_jobs`` asks the adapter for agent payloads;
``finalize_cluster_result`` scores uploaded artifacts and attaches fingerprint.
"""

from __future__ import annotations

import importlib
import json
import traceback
from pathlib import Path
from typing import Any

from src.adapters.base import Adapter
from src.spec.schema import Spec


def load_adapter(name: str) -> Adapter:
    module = importlib.import_module(f"src.adapters.{name}.executor")
    return module.ADAPTER()


def run_job(adapter: Adapter, spec: Spec, train_seed: int) -> dict:
    """Train with one seed, then evaluate the model with every inference seed.

    Never raises: a crash becomes status="failed" + the traceback, so the caller
    can record it (a failed run is a ledger entry too) and carry on.
    """
    split_seed = spec.seeds.split
    result = {"train_seed": train_seed, "split_seed": split_seed, "status": "completed"}
    try:
        trained = adapter.train(spec, train_seed, split_seed)
        result.update(
            checkpoint_hash=trained.checkpoint_hash,
            split_hash=trained.split_hash,
            stopped_early=trained.stopped_early,
            learning_curve=trained.learning_curve,
            metrics={
                str(infer_seed): adapter.evaluate(trained, infer_seed, spec.metrics)
                for infer_seed in spec.seeds.infer
            },
            determinism=adapter.check_determinism(
                trained, spec.seeds.infer[0], spec.metrics
            ),
            fingerprint=adapter.fingerprint(),
        )
    except Exception:
        result["status"] = "failed"
        result["error"] = traceback.format_exc()
    return result


def build_cluster_jobs(
    adapter: Adapter,
    spec: Spec,
    train_seed: int,
    *,
    checkpoint_path: str | None = None,
    job_id_prefix: str | None = None,
) -> list[dict]:
    """Ask the adapter to build agent job payloads for one train seed.

    When ``checkpoint_path`` is omitted, returns a train job only. After training
    finishes on the cluster, call again with the checkpoint to get evaluate jobs
    (one per inference seed). Metrics stay on the adapter side via finalize.
    """
    prefix = job_id_prefix or f"{spec.adapter}-seed{train_seed}"
    if checkpoint_path is None:
        return [
            adapter.build_cluster_job(
                "train",
                spec,
                train_seed=train_seed,
                job_id=f"{prefix}-train",
            )
        ]
    return [
        adapter.build_cluster_job(
            "evaluate",
            spec,
            train_seed=train_seed,
            infer_seed=infer_seed,
            checkpoint_path=checkpoint_path,
            job_id=f"{prefix}-eval-{infer_seed}",
        )
        for infer_seed in spec.seeds.infer
    ]


def _parse_fingerprint(artifacts: dict[str, Any]) -> dict | None:
    raw = artifacts.get("fingerprint.json")
    if raw is None:
        return None
    if isinstance(raw, (str, Path)) and Path(str(raw)).is_file():
        text = Path(str(raw)).read_text(encoding="utf-8")
    else:
        text = str(raw)
    return json.loads(text)


def finalize_cluster_result(
    adapter: Adapter,
    spec: Spec,
    agent_result: dict[str, Any],
    *,
    infer_seed: int | None = None,
) -> dict[str, Any]:
    """Turn an agent upload into a scored SeedGuard result.

    The agent must not score. This runner step uses the adapter to compute the
    user-selected metrics and restores fingerprint on the cluster path.
    """
    result = {
        "job_id": agent_result.get("job_id"),
        "slurm_job_id": agent_result.get("slurm_job_id"),
        "mode": agent_result.get("mode"),
        "status": agent_result.get("status", "failed"),
    }
    if agent_result.get("status") != "completed":
        result["error"] = agent_result.get("error", "cluster job failed")
        return result

    artifacts = agent_result.get("artifacts") or {}
    mode = agent_result.get("mode")
    try:
        if mode == "evaluate":
            metrics = adapter.score_uploaded(artifacts, spec.metrics)
            seed_key = str(
                infer_seed
                if infer_seed is not None
                else agent_result.get("infer_seed", "0")
            )
            result["metrics"] = {seed_key: metrics}
            result["fingerprint"] = (
                _parse_fingerprint(artifacts) or adapter.fingerprint()
            )
        elif mode == "train":
            result["fingerprint"] = (
                _parse_fingerprint(artifacts) or adapter.fingerprint()
            )
        else:
            raise ValueError(f"unknown agent result mode {mode!r}")
        result["status"] = "completed"
    except Exception:
        result["status"] = "failed"
        result["error"] = traceback.format_exc()
    return result
