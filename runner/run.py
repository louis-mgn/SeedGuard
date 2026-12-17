"""
Job runner: ONE job = ONE training seed + all its inference seeds.

This is the *innermost* unit of Mode A. On the cluster it runs inside
Singularity (started by SlurmBackend). Locally, LocalProcessBackend starts
the same CLI as a subprocess.

This file does not loop over train seeds, does not decide stopping, and does
not talk to the API — those belong to ``run_experiment`` / the agent.

Usage:
    - imported:  from runner.run import load_adapter, run_job
    - CLI / node: python -m runner.run spec.yaml --train-seed 1 --out seed1.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

import yaml

from src.adapters.base import Adapter
from src.provenance import capture_fingerprint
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
        "fingerprint": capture_fingerprint(adapter, spec.adapter, spec.backbone),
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
            determinism=None
            if evaluating
            else adapter.check_determinism(trained, spec.seeds.infer[0], spec.metrics),
        )
    except Exception:
        result["status"] = "failed"
        result["error"] = traceback.format_exc()
    return result


def main(argv: list[str] | None = None) -> int:
    """Container / Slurm entrypoint: run ONE job and write its JSON to --out."""
    parser = argparse.ArgumentParser(
        description="Run one SeedGuard job (one train seed, all infer seeds)."
    )
    parser.add_argument("spec_path", help="Path to the experiment YAML spec")
    parser.add_argument(
        "--train-seed",
        type=int,
        required=True,
        help="Train seed, or the index into spec.checkpoints in evaluate mode",
    )
    parser.add_argument("--out", required=True, help="Where to write the result JSON")
    args = parser.parse_args(argv)

    # Load YAML here so we do not depend on Spec.from_yaml (removed on this branch).
    with open(args.spec_path, encoding="utf-8") as handle:
        spec = Spec.model_validate(yaml.safe_load(handle))
    adapter = load_adapter(spec.adapter)
    adapter.manifest.validate_spec(spec)

    unit = (
        spec.checkpoints[args.train_seed]
        if spec.mode == "evaluate"
        else args.train_seed
    )
    result = run_job(adapter, spec, unit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
