"""
Job runner: ONE job = ONE training seed + all its inference seeds.

This file does not loop over train seeds, does not print a seed matrix and does
not decide where results are saved: that is the job of whoever launches jobs
(run_local.py today, the scheduler later).

Two ways to use it:
  - imported:         from runner.run_job import load_adapter, run_job
  - container entry:  python -m runner.run_job spec.yaml --train-seed 1 --out /out/seed1.json
"""

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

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


# =========== Alternative use


def main():
    """Container entrypoint: run ONE job and write its result to --out."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("spec_path")
    parser.add_argument("--train-seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    spec = Spec.from_yaml(args.spec_path)
    adapter = load_adapter(spec.adapter)
    adapter.manifest.validate_spec(spec)

    result = run_job(adapter, spec, args.train_seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    sys.exit(
        0 if result["status"] == "completed" else 1
    )  # lets Slurm/Docker see the failure


if __name__ == "__main__":
    main()
