"""Local scheduler backend.

Moves the "loop over train seeds + save JSON" logic out of ``src/api/main.py``.
Jobs still run through ``runner.run.run_job`` (one train seed, all infer seeds).

Case 1 (default):
- If ``stopping`` is None, run every train seed listed in the spec (old behaviour).
- If ``stopping`` is set, launch seeds in batches and stop early when scores are
  stable enough (see ``src.scheduler.stopping``).
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from src.adapters.base import Adapter
from src.scheduler.stopping import StoppingConfig, next_batch, should_stop_sampling
from src.spec.schema import Spec
from runner.run import run_job


def score_job(job: dict[str, Any], metric: str) -> float | None:
    """One number per completed train seed: mean of ``metric`` over infer seeds."""
    if job.get("status") != "completed":
        return None
    metrics = job.get("metrics") or {}
    values = []
    for infer_metrics in metrics.values():
        if isinstance(infer_metrics, dict) and metric in infer_metrics:
            values.append(float(infer_metrics[metric]))
    if not values:
        return None
    return float(mean(values))


def run_local_experiment(
    adapter: Adapter,
    spec: Spec,
    out_dir: str | Path,
    *,
    stopping: StoppingConfig | None = None,
    metric: str | None = None,
) -> dict[str, Any]:
    """Run training jobs locally and write one JSON file per train seed.

    Args:
            adapter: Loaded SeedGuard adapter.
            spec: Validated experiment spec.
            out_dir: Directory for ``seed<N>.json`` result files.
            stopping: Optional Case-1 adaptive rules. ``None`` = run all train seeds.
            metric: Metric used for adaptive stopping (defaults to ``spec.metrics[0]``).

    Returns:
            A summary dict with ``jobs``, ``seeds_run``, ``stopped``, and ``stop_info``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seed_pool = list(spec.seeds.train) or list(spec.checkpoints)
    chosen_metric = metric or spec.metrics[0]
    jobs: dict[int, dict[str, Any]] = {}
    seeds_run: list[int] = []
    decisions: list[dict[str, Any]] = []

    # Non-adaptive path: preserve previous API behaviour.
    if stopping is None:
        for train_seed in seed_pool:
            job = run_job(adapter, spec, train_seed)
            _write_job(out_path, train_seed, job)
            jobs[train_seed] = job
            seeds_run.append(train_seed)
        return {
            "jobs": jobs,
            "seeds_run": seeds_run,
            "metric": chosen_metric,
            "stopped": True,
            "stop_info": {"reason": "ran_all_listed_seeds"},
            "decisions": decisions,
        }

    cfg = StoppingConfig(
        min_seeds=stopping.min_seeds,
        max_seeds=(
            stopping.max_seeds if stopping.max_seeds is not None else len(seed_pool)
        ),
        batch_size=stopping.batch_size,
        stability_threshold=stopping.stability_threshold,
    )

    stop_info: dict[str, Any] = {"reason": "seed_pool_exhausted"}
    stopped = False

    while True:
        batch = next_batch(seed_pool, seeds_run, cfg)
        if not batch:
            stopped = True
            stop_info = {"reason": "seed_pool_exhausted"}
            break

        for train_seed in batch:
            job = run_job(adapter, spec, train_seed)
            _write_job(out_path, train_seed, job)
            jobs[train_seed] = job
            seeds_run.append(train_seed)

        scores = [score_job(jobs[seed], chosen_metric) for seed in seeds_run]
        stopped, stop_info = should_stop_sampling(
            scores,
            seeds_completed=len(seeds_run),
            seeds_available=len(seed_pool),
            config=cfg,
        )
        decisions.append(
            {
                "batch": batch,
                "seeds_run_so_far": list(seeds_run),
                "stop": stopped,
                "info": stop_info,
            }
        )
        if stopped:
            break

    return {
        "jobs": jobs,
        "seeds_run": seeds_run,
        "metric": chosen_metric,
        "stopped": stopped,
        "stop_info": stop_info,
        "decisions": decisions,
    }


def _write_job(out_dir: Path, train_seed: int, job: dict[str, Any]) -> Path:
    path = out_dir / f"seed{train_seed}.json"
    path.write_text(json.dumps(job, indent=2))
    return path
