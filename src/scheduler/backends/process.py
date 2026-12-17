"""Local LEGACY backend: one ``python -m runner.run`` subprocess per seed.

Use this on a laptop / login node to prove the experiment loop without Slurm.
Same JSON contract as the Slurm backend.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import yaml

from src.scheduler.backends.base import (
    ExperimentCancelled,
    ShouldStop,
    frozen_spec_dict,
)
from src.spec.schema import Spec


class LocalProcessBackend:
    """Runs the runner CLI in separate processes (sequential).

    Same ``seedN.json`` contract as ``SlurmBackend``, so the agent loop is identical.
    """

    def __init__(
        self,
        *,
        workdir: str | Path | None = None,
        python: str | None = None,
        env: dict[str, str] | None = None,
        should_stop: ShouldStop | None = None,
    ):
        self.workdir = (
            Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="sg-local-"))
        )
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.python = python or sys.executable
        self.env = {**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", ".")}
        if env:
            self.env.update(env)
        self.should_stop = should_stop

    def run_batch(self, spec: Spec, seeds: list[int]) -> dict[int, dict[str, Any]]:
        """Freeze the spec to YAML, then run one ``runner.run`` process per seed."""
        run_dir = self.workdir / f"batch_{os.getpid()}_{seeds[0] if seeds else 0}"
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = run_dir / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(frozen_spec_dict(spec), sort_keys=True),
            encoding="utf-8",
        )

        results: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            if self.should_stop and self.should_stop():
                raise ExperimentCancelled(f"cancelled before seed {seed}")
            out = run_dir / f"seed{seed}.json"
            cmd = [
                self.python,
                "-m",
                "runner.run",
                str(spec_path),
                "--train-seed",
                str(seed),
                "--out",
                str(out),
            ]
            try:
                completed = subprocess.run(
                    cmd,
                    cwd=Path.cwd(),
                    env=self.env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if out.is_file():
                    results[seed] = json.loads(out.read_text(encoding="utf-8"))
                else:
                    results[seed] = {
                        "train_seed": seed,
                        "split_seed": spec.seeds.split,
                        "status": "failed",
                        "error": (
                            f"runner exited {completed.returncode} without writing {out}\n"
                            f"stdout:\n{completed.stdout[-2000:]}\n"
                            f"stderr:\n{completed.stderr[-2000:]}"
                        ),
                    }
            except Exception:
                results[seed] = {
                    "train_seed": seed,
                    "split_seed": spec.seeds.split,
                    "status": "failed",
                    "error": traceback.format_exc(),
                }
        return results
