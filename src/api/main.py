"""
Local backend: temporary stand-in for the combo api/scheduler.

  1. validate the YAML (stop here if it is invalid)
  2. run one job per train seed (a failed job does not stop the others)
  3. save each result in results/<config name>/seed<N>.json
  4. print the seed matrix

Usage:  python3 main.py [config.yaml]      (default: config.yaml at the project root)

Documentation says that src/api/main.py will be the FastAPI app, the entry point that receives uploaded specs. 
The local runner temporarily living there is fine for now, but when you build the API move it to
src/scheduler/backends/local.py (see doc)
"""
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.spec.schema import Spec
from runner.run import load_adapter, run_job


def print_matrix(spec: Spec, jobs: dict) -> None:
    metric = spec.metrics[0]
    print(f"\nSeed matrix for {metric} (rows = train seeds, columns = infer seeds)")
    print("train\\infer " + "  ".join(f"{s:>8}" for s in spec.seeds.infer))
    for train_seed, job in jobs.items():
        if job["status"] != "completed":
            print(f"{train_seed:>11}   FAILED (see the results file)")
            continue
        row = "  ".join(f"{job['metrics'][str(s)][metric]:8.4f}" for s in spec.seeds.infer)
        print(f"{train_seed:>11} {row}   ckpt={job['checkpoint_hash']}")


def main(config_path: str) -> None:
    # 1) Validation: the user's mistake, detected BEFORE anything runs -> stop.
    try:
        spec = Spec.from_yaml(config_path)
        adapter = load_adapter(spec.adapter)
        adapter.manifest.validate_spec(spec)          # manifest-level checks
    except (ValidationError, ValueError, ImportError, yaml.YAMLError, FileNotFoundError) as e:
        sys.exit(f"Invalid spec file:\n{e}")

    # 2) + 3) One job per train seed, each result saved in its own file.
    out_dir = Path("results") / Path(config_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for train_seed in spec.seeds.train:
        job = run_job(adapter, spec, train_seed)      # never raises
        path = out_dir / f"seed{train_seed}.json"
        path.write_text(json.dumps(job, indent=2))
        print(f"seed {train_seed}: {job['status']} -> {path}")
        jobs[train_seed] = job

    # 4) Display
    print_matrix(spec, jobs)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    default_config = Path(__file__).resolve().parents[2] / "config.yaml"
    main(sys.argv[1] if len(sys.argv) == 2 else str(default_config))