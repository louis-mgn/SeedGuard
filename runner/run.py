"""
Job runner: ONE job = ONE training seed + all its inference seeds.

This file does not loop over train seeds, does not print a seed matrix and does
not decide where results are saved: that is the job of whoever launches jobs
(run_local.py today, the scheduler later).

Usage:
    - importing it from runner.run import load_adapter, run_job
"""

import importlib
import traceback

from src.adapters.base import Adapter
from src.spec.schema import Spec


def load_adapter(name: str) -> Adapter:
    module = importlib.import_module(f"src.adapters.{name}.executor")
    return module.ADAPTER()


def run_job(adapter: Adapter, spec: Spec, unit: int | str) -> dict:
    """Train with one seed, then evaluate the model with every inference seed.

    Never raises: a crash becomes status="failed" + the traceback, so the caller
    can record it (a failed run is a ledger entry too) and carry on.
    """
    split_seed = spec.seeds.split
    evaluating = spec.mode == "evaluate"
    result = {
        "train_seed": None if evaluating else unit,
        "checkpoint": unit if evaluating else None,
        "split_seed": split_seed,
        "mode": spec.mode,
        "status": "completed",
    }
    try:
        trained = (
            adapter.load(spec, unit)
            if evaluating
            else adapter.train(spec, unit, split_seed)
        )
        result.update(
            checkpoint_hash=trained.checkpoint_hash,
            split_hash=trained.split_hash,
            stopped_early=trained.stopped_early,
            learning_curve=trained.learning_curve,
            metrics={
                str(infer_seed): adapter.evaluate(trained, infer_seed, spec.metrics)
                for infer_seed in spec.seeds.infer
            },  # str: same keys as in the JSON file
            determinism=adapter.check_determinism(
                trained, spec.seeds.infer[0], spec.metrics
            ),
            fingerprint=adapter.fingerprint(),
        )
    except Exception:
        result["status"] = "failed"
        result["error"] = traceback.format_exc()
    return result
