"""
Local backend entrypoint.

Validates the YAML, then hands the seed loop to the local scheduler backend.
(The scheduler decides which train seeds to run; the runner executes one job.)

Usage:  python -m src.api.main [config.yaml]

Optional adaptive Case-1 sampling (min/max seeds + stability):
  python -m src.api.main config.yaml --adaptive
  python -m src.api.main config.yaml --adaptive --min-seeds 2 --batch-size 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from runner.run import load_adapter
from src.scheduler.backends.local import run_local_experiment
from src.scheduler.stopping import StoppingConfig
from src.spec.schema import Spec


def print_matrix(spec: Spec, jobs: dict) -> None:
	metric = spec.metrics[0]
	print(f"\nSeed matrix for {metric} (rows = train seeds, columns = infer seeds)")
	print("train\\infer " + "  ".join(f"{s:>8}" for s in spec.seeds.infer))
	for train_seed, job in jobs.items():
		if job["status"] != "completed":
			print(f"{train_seed:>11}   FAILED (see the results file)")
			continue
		row = "  ".join(
			f"{job['metrics'][str(s)][metric]:8.4f}" for s in spec.seeds.infer
		)
		print(f"{train_seed:>11} {row}   ckpt={job['checkpoint_hash']}")


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	default_config = Path(__file__).resolve().parents[2] / "config.yaml"
	parser.add_argument(
		"config_path",
		nargs="?",
		default=str(default_config),
		help="Path to the experiment YAML (default: config.yaml at repo root)",
	)
	parser.add_argument(
		"--adaptive",
		action="store_true",
		help="Enable Case-1 adaptive training-seed sampling",
	)
	parser.add_argument("--min-seeds", type=int, default=2)
	parser.add_argument("--max-seeds", type=int, default=None)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument(
		"--stability-threshold",
		type=float,
		default=0.05,
		help="Max relative std (std/mean) that still counts as stable",
	)
	args = parser.parse_args(argv)

	try:
		spec = Spec.from_yaml(args.config_path)
		adapter = load_adapter(spec.adapter)
		adapter.manifest.validate_spec(spec)
	except (ValidationError, ValueError, ImportError, yaml.YAMLError, FileNotFoundError) as e:
		sys.exit(f"Invalid spec file:\n{e}")

	out_dir = Path("results") / Path(args.config_path).stem
	stopping = None
	if args.adaptive:
		stopping = StoppingConfig(
			min_seeds=args.min_seeds,
			max_seeds=args.max_seeds,
			batch_size=args.batch_size,
			stability_threshold=args.stability_threshold,
		)

	summary = run_local_experiment(
		adapter,
		spec,
		out_dir,
		stopping=stopping,
	)

	for train_seed in summary["seeds_run"]:
		job = summary["jobs"][train_seed]
		print(f"seed {train_seed}: {job['status']} -> {out_dir / f'seed{train_seed}.json'}")

	print_matrix(spec, summary["jobs"])
	print(
		f"\nScheduler stop: {summary['stop_info'].get('reason')} "
		f"(seeds_run={summary['seeds_run']})"
	)


if __name__ == "__main__":
	main()
