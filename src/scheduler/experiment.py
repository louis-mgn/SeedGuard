"""Backend-agnostic experiment loop driven by ``decide()``.

This is the *brain* of Option 2 on the agent side:

  while True:
      decision = decide(spec, stopping, jobs_so_far)
      if decision.action == "stop": break
      results = backend.run_batch(spec, decision.seeds)
      merge results into jobs_so_far

Callbacks (`on_seed_done`, `on_decision`) let the agent POST to the API
without this module knowing about HTTP.

Does not import adapters. Leaves
``src.scheduler.backends.local.run_local_experiment`` unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.scheduler.backends.base import Backend
from src.scheduler.decide import decide
from src.spec.schema import Spec

OnSeedDone = Callable[[int, dict[str, Any]], None]
OnDecision = Callable[[dict[str, Any]], None]


def run_experiment(
    spec: Spec,
    backend: Backend,
    *,
    stopping: dict[str, Any] | None = None,
    finished: dict[int, dict[str, Any]] | None = None,
    on_seed_done: OnSeedDone | None = None,
    on_decision: OnDecision | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run batches until ``decide`` says stop.

    Args:
            spec: Validated experiment spec.
            backend: Executes each batch of train seeds (local or Slurm).
            stopping: Optional stopping rule dict (YAML/API shape). ``None`` = all seeds.
            finished: Prior results (for resume); copied then extended.
            on_seed_done: Optional callback after each seed result is known.
            on_decision: Optional callback after each decide() call (incl. final stop).
            out_dir: If set, write ``seedN.json`` files here as results arrive.
    """
    jobs: dict[int, dict[str, Any]] = dict(finished or {})
    seeds_run: list[int] = sorted(jobs.keys())
    decisions: list[dict[str, Any]] = []
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    stop_info: dict[str, Any] = {"reason": "not_started"}

    while True:
        decision = decide(spec, stopping, jobs)
        decisions.append(decision)
        if on_decision:
            on_decision(decision)
        if decision["action"] == "stop":
            stop_info = decision["info"]
            break

        batch = list(decision["seeds"])
        results = backend.run_batch(spec, batch)
        missing = [seed for seed in batch if seed not in results]
        if missing:
            raise RuntimeError(f"Backend returned no result for seeds {missing}")

        for seed in batch:
            jobs[seed] = results[seed]
            seeds_run.append(seed)
            if out_path:
                (out_path / f"seed{seed}.json").write_text(
                    json.dumps(results[seed], indent=2),
                    encoding="utf-8",
                )
            if on_seed_done:
                on_seed_done(seed, results[seed])

    metric = (
        (stopping or {}).get("metric") if isinstance(stopping, dict) else None
    ) or spec.metrics[0]
    return {
        "jobs": jobs,
        "seeds_run": seeds_run,
        "metric": metric,
        "stopped": True,
        "stop_info": stop_info,
        "decisions": decisions,
    }
