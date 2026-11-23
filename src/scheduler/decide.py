"""Pure Case-1 decision: which train seeds to run next, or stop.

Does not start jobs, touch Slurm, or import adapters. Safe to call from the
agent loop (Option 2) or later from the API (Option 3).

Existing ``stopping.next_batch`` / ``should_stop_sampling`` stay unchanged;
this module wraps them and counts only **completed** seeds toward min/max.
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Literal

from src.scheduler.stopping import StoppingConfig, next_batch, should_stop_sampling
from src.spec.schema import Spec

Action = Literal["run", "stop"]


def score_finished_job(job: dict[str, Any], metric: str) -> float | None:
    """Mean of ``metric`` over infer seeds; None if the job is not completed."""
    if job.get("status") != "completed":
        return None
    metrics = job.get("metrics") or {}
    values = [
        float(infer[metric])
        for infer in metrics.values()
        if isinstance(infer, dict) and metric in infer
    ]
    return float(mean(values)) if values else None


def _completed_seeds(finished: dict[int, dict[str, Any]]) -> list[int]:
    """Only successful jobs count toward min_seeds / max_seeds / stability."""
    return sorted(
        seed for seed, job in finished.items() if job.get("status") == "completed"
    )


def _rule_from_mapping(raw: dict[str, Any] | StoppingConfig | None) -> StoppingConfig:
    """Normalize API/YAML stopping dicts into ``StoppingConfig``."""
    if raw is None:
        return StoppingConfig()
    if isinstance(raw, StoppingConfig):
        return raw
    return StoppingConfig(
        min_seeds=int(raw.get("min_seeds", 3)),
        max_seeds=raw.get("max_seeds"),
        batch_size=int(raw.get("batch_size", 2)),
        stability_threshold=float(raw.get("stability_threshold", 0.05)),
    )


def decide(
    spec: Spec,
    stopping_rule: dict[str, Any] | StoppingConfig | None,
    finished_results: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Decide the next action from stored results only.

    Args:
            spec: Experiment spec (seed pool + default metric).
            stopping_rule: ``StoppingConfig``, a YAML/API ``stopping`` dict, or
                    ``None`` (run every listed train seed in one batch).
            finished_results: ``{train_seed: job_dict}`` already stored (any status).

    Returns:
            ``{"action": "run"|"stop", "seeds": [...], "info": {...}}``.
            When ``action == "run"``, ``seeds`` is the next batch to launch.
    """
    seed_pool = list(spec.seeds.train) or list(range(len(spec.checkpoints)))
    attempted = sorted(finished_results.keys())

    # No adaptive rule: one shot with every seed not yet attempted.
    if stopping_rule is None:
        remaining = [seed for seed in seed_pool if seed not in set(attempted)]
        if not remaining:
            return {
                "action": "stop",
                "seeds": [],
                "info": {"reason": "ran_all_listed_seeds"},
            }
        return {
            "action": "run",
            "seeds": remaining,
            "info": {"reason": "run_all_listed_seeds"},
        }

    cfg = _rule_from_mapping(stopping_rule)
    metric = (
        stopping_rule.get("metric") if isinstance(stopping_rule, dict) else None
    ) or spec.metrics[0]

    completed = _completed_seeds(finished_results)
    scores = [score_finished_job(finished_results[seed], metric) for seed in completed]

    # Cap max_seeds against the pool; failed attempts do not fill the cap.
    effective = StoppingConfig(
        min_seeds=cfg.min_seeds,
        max_seeds=cfg.max_seeds if cfg.max_seeds is not None else len(seed_pool),
        batch_size=cfg.batch_size,
        stability_threshold=cfg.stability_threshold,
    )

    stop, info = should_stop_sampling(
        scores,
        seeds_completed=len(completed),
        seeds_available=len(seed_pool),
        config=effective,
    )
    info = {
        **info,
        "metric": metric,
        "completed_seeds": completed,
        "attempted_seeds": attempted,
        "failed_seeds": sorted(
            seed
            for seed, job in finished_results.items()
            if job.get("status") == "failed"
        ),
    }

    if stop:
        return {"action": "stop", "seeds": [], "info": info}

    # next_batch uses "already_run" for pool membership; use attempted seeds so
    # we do not re-queue a failed seed unless the caller removed it from finished.
    batch = next_batch(seed_pool, attempted, effective)
    if not batch:
        info = {**info, "reason": "seed_pool_exhausted"}
        return {"action": "stop", "seeds": [], "info": info}

    return {
        "action": "run",
        "seeds": batch,
        "info": {**info, "reason": "need_more_seeds"},
    }
