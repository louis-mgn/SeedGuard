"""Slurm backend: one sbatch job per train seed, each running the runner in a container.

Cluster-only. For Windows / laptop proofs use ``LocalProcessBackend`` instead.

Flow per batch
--------------
1. Write frozen ``spec.yaml`` under ``workdir``.
2. For each seed: reuse an unposted ``seedN.json``, adopt a still-queued
   ``sg-<exp>-seedN`` job (agent restart), or ``sbatch`` a new one that
   ``singularity exec`` → ``python -m runner.run …``.
3. Poll ``squeue`` until each job leaves the queue; read its final state from ``sacct``.
4. Read ``seedN.json``; if missing, retry once with ``--exclude`` the bad node.

Paths are fixed per experiment (``workdir/jobs/seedN.*``) so a restarted agent
finds the same files.
"""

from __future__ import annotations

import getpass
import json
import shlex
import subprocess
import time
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


class SlurmBackend:
    """Implements the ``Backend`` protocol via Slurm + Singularity (Mode A)."""

    def __init__(
        self,
        *,
        workdir: str | Path,
        project_dir: str | Path | None = None,
        sif: str,
        sbatch_args: list[str] | None = None,
        binds: list[str] | None = None,
        env: dict[str, str] | None = None,
        nv: bool = True,
        poll_seconds: int = 30,
        max_retries: int = 1,
        max_parallel: int = 0,
        experiment_id: str = "exp",
        should_stop: ShouldStop | None = None,
    ):
        self.workdir = Path(workdir).resolve()  # absolute: the script cds elsewhere
        self.project_dir = Path(project_dir).resolve() if project_dir else None
        self.sif = sif  # singularity image that contains the runner + adapter deps
        self.sbatch_args = list(
            sbatch_args or ["--gres=gpu:1", "--mem=8G", "--time=01:00:00"]
        )
        self.binds = list(binds or [])
        self.nv = nv
        self.env = dict(env or {})
        self.poll_seconds = poll_seconds
        self.max_retries = max_retries
        self.max_parallel = max_parallel  # 0 = submit the whole batch at once
        self.experiment_id = experiment_id
        self.should_stop = should_stop

    def _sh(
        self, args: list[str], *, input_text: str | None = None
    ) -> subprocess.CompletedProcess:
        """Run a shell helper (sbatch / squeue / sacct / scancel) without raising."""
        return subprocess.run(
            args,
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
        )

    def job_name(self, seed: int) -> str:
        return f"sg-{self.experiment_id[:8]}-seed{seed}"

    def _submit(
        self, run_dir: Path, spec_path: Path, seed: int, exclude: str | None = None
    ) -> str:
        """Write an sbatch script and return the Slurm job id."""
        out_json = run_dir / f"seed{seed}.json"
        out_json.unlink(
            missing_ok=True
        )  # a stale file would look like this job's result
        log_path = run_dir / f"seed{seed}.log"
        exports = "\n".join(
            f"export {key}={shlex.quote(value)}" for key, value in self.env.items()
        )
        flags = ["--nv"] if self.nv else []
        flags += [f"--bind {shlex.quote(b)}" for b in self.binds]
        opts = " ".join(flags)
        cwd = shlex.quote(str(self.project_dir or run_dir))
        script = f"""#!/bin/bash
#SBATCH --job-name={self.job_name(seed)}
#SBATCH --output={log_path}
{exports}
cd {cwd}
singularity exec {opts} --pwd {cwd} {shlex.quote(self.sif)} \\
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

    def _find_queued(self, seed: int) -> str | None:
        """Job id of a pending/running job left by a previous agent for this seed."""
        result = self._sh(
            [
                "squeue",
                "-h",
                "-u",
                getpass.getuser(),
                "-n",
                self.job_name(seed),
                "-o",
                "%i",
            ]
        )
        if result.returncode != 0:
            return None
        ids = result.stdout.split()
        return ids[0] if ids else None

    def _alive(self, job_ids: list[str]) -> set[str] | None:
        """Job ids still in ``squeue``. ``None`` means the query failed transiently."""
        if not job_ids:
            return set()
        result = self._sh(["squeue", "-h", "-o", "%i", "-j", ",".join(job_ids)])
        if result.returncode != 0 and "Invalid job id" not in (result.stderr or ""):
            return None
        return set(result.stdout.split())

    def _final_state(self, job_id: str) -> tuple[str, str]:
        """``(State, NodeList)`` from sacct; empty strings if accounting is unavailable."""
        out = self._sh(
            ["sacct", "-j", job_id, "-X", "-n", "-P", "-o", "State,NodeList"]
        ).stdout.strip()
        if not out:
            return "", ""
        state, _, nodes = out.splitlines()[0].partition("|")
        return state.strip(), nodes.strip()

    def _cancel(self, job_ids: list[str]) -> None:
        if job_ids:
            self._sh(["scancel", *job_ids])

    def run_batch(self, spec: Spec, seeds: list[int]) -> dict[int, dict[str, Any]]:
        """Submit all seeds, wait for each, return ``{seed: job_dict}`` (failures included)."""
        run_dir = self.workdir / "jobs"
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = self.workdir / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(frozen_spec_dict(spec), sort_keys=True),
            encoding="utf-8",
        )

        def failed(seed: int, error: str) -> dict[str, Any]:
            return {
                "train_seed": seed,
                "split_seed": spec.seeds.split,
                "status": "failed",
                "error": error,
            }

        jobs: dict[int, dict[str, Any]] = {}
        pending: dict[int, str] = {}
        attempts = {seed: 0 for seed in seeds}
        to_submit: list[int] = []

        for seed in seeds:
            out = run_dir / f"seed{seed}.json"
            existing = self._find_queued(seed)
            if existing:
                pending[seed] = existing
            elif out.is_file():
                # Finished under a previous agent but never posted to the API.
                jobs[seed] = json.loads(out.read_text(encoding="utf-8"))
            else:
                to_submit.append(seed)

        def fill_slots() -> None:
            while to_submit and (
                not self.max_parallel or len(pending) < self.max_parallel
            ):
                seed = to_submit.pop(0)
                try:
                    pending[seed] = self._submit(run_dir, spec_path, seed)
                except Exception:
                    jobs[seed] = failed(seed, traceback.format_exc())

        fill_slots()
        while pending or to_submit:
            if self.should_stop and self.should_stop():
                self._cancel(list(pending.values()))
                raise ExperimentCancelled(
                    f"scancel'd jobs {sorted(pending.values())} for {self.experiment_id}"
                )
            time.sleep(self.poll_seconds)
            alive = self._alive(list(pending.values()))
            if alive is None:
                continue
            for seed, job_id in list(pending.items()):
                if job_id in alive:
                    continue
                del pending[seed]
                state, nodes = self._final_state(job_id)
                slurm = {
                    "job_id": job_id,
                    "state": state or None,
                    "nodes": nodes or None,
                }
                out = run_dir / f"seed{seed}.json"
                if out.is_file():
                    # The runner's JSON is the source of truth, even if Slurm says FAILED.
                    jobs[seed] = {
                        **json.loads(out.read_text(encoding="utf-8")),
                        "slurm": slurm,
                    }
                    continue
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
                    **failed(
                        seed,
                        f"No result file after Slurm job {job_id} "
                        f"(state {state or '?'}) on {nodes or '?'}. "
                        f"See {run_dir / f'seed{seed}.log'}",
                    ),
                    "slurm": slurm,
                }
            fill_slots()
        return jobs
