"""Slurm backend: one sbatch job per train seed, each running the runner in a container.

Cluster-only. For Windows / laptop proofs use ``LocalProcessBackend`` instead.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from src.spec.schema import Spec


class SlurmBackend:
    def __init__(
        self,
        *,
        workdir: str | Path,
        project_dir: str | Path,
        sif: str,
        sbatch_args: list[str] | None = None,
        binds: list[str] | None = None,
        env: dict[str, str] | None = None,
        poll_seconds: int = 30,
        max_retries: int = 1,
        experiment_id: str = "exp",
    ):
        self.workdir = Path(workdir)
        self.project_dir = Path(project_dir)
        self.sif = sif
        self.sbatch_args = list(sbatch_args or ["--gres=gpu:1", "--mem=8G", "--time=01:00:00"])
        self.binds = list(binds or [])
        self.env = dict(env or {})
        self.poll_seconds = poll_seconds
        self.max_retries = max_retries
        self.experiment_id = experiment_id

    def _sh(self, args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            args,
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
        )

    def _submit(self, run_dir: Path, spec_path: Path, seed: int, exclude: str | None = None) -> str:
        out_json = run_dir / f"seed{seed}.json"
        log_path = run_dir / f"seed{seed}.log"
        job_name = f"sg-{self.experiment_id[:8]}-seed{seed}"
        exports = "\n".join(
            f"export {key}={shlex.quote(value)}" for key, value in self.env.items()
        )
        binds = " ".join(f"--bind {shlex.quote(b)}" for b in self.binds)
        script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={log_path}
{exports}
cd {shlex.quote(str(self.project_dir))}
singularity exec --nv {binds} --pwd {shlex.quote(str(self.project_dir))} {shlex.quote(self.sif)} \\
  python -m runner.run {shlex.quote(str(spec_path))} --train-seed {seed} --out {shlex.quote(str(out_json))}
"""
        script_path = run_dir / f"seed{seed}.sbatch"
        script_path.write_text(script, encoding="utf-8")
        cmd = ["sbatch", "--parsable", *self.sbatch_args]
        if exclude:
            cmd.append(f"--exclude={exclude}")
        cmd.append(str(script_path))
        result = self._sh(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"sbatch failed: {result.stderr.strip()}")
        return result.stdout.strip().split(";")[0]

    def _alive(self, job_ids: list[str]) -> set[str] | None:
        if not job_ids:
            return set()
        result = self._sh(["squeue", "-h", "-o", "%i", "-j", ",".join(job_ids)])
        if result.returncode != 0 and "Invalid job id" not in (result.stderr or ""):
            return None
        return set(result.stdout.split())

    def run_batch(self, spec: Spec, seeds: list[int]) -> dict[int, dict[str, Any]]:
        run_dir = self.workdir / f"run_{int(time.time())}"
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = run_dir / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )

        pending: dict[int, str] = {}
        attempts = {seed: 0 for seed in seeds}
        jobs: dict[int, dict[str, Any]] = {}

        for seed in seeds:
            try:
                pending[seed] = self._submit(run_dir, spec_path, seed)
            except Exception:
                jobs[seed] = {
                    "train_seed": seed,
                    "split_seed": spec.seeds.split,
                    "status": "failed",
                    "error": traceback.format_exc(),
                }

        while pending:
            time.sleep(self.poll_seconds)
            alive = self._alive(list(pending.values()))
            if alive is None:
                continue
            for seed, job_id in list(pending.items()):
                if job_id in alive:
                    continue
                out = run_dir / f"seed{seed}.json"
                if out.is_file():
                    jobs[seed] = json.loads(out.read_text(encoding="utf-8"))
                    del pending[seed]
                    continue
                nodes = self._sh(
                    ["sacct", "-j", job_id, "-X", "-n", "-P", "-o", "NodeList"]
                ).stdout.strip()
                if attempts[seed] < self.max_retries:
                    attempts[seed] += 1
                    try:
                        pending[seed] = self._submit(
                            run_dir, spec_path, seed, exclude=nodes or None
                        )
                        continue
                    except Exception:
                        pass
                jobs[seed] = {
                    "train_seed": seed,
                    "split_seed": spec.seeds.split,
                    "status": "failed",
                    "error": (
                        f"No result file after Slurm job {job_id} on {nodes or '?'}. "
                        f"See {run_dir / f'seed{seed}.log'}"
                    ),
                }
                del pending[seed]
        return jobs
