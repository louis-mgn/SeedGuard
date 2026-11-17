"""Agnostic Slurm transport agent.

The agent only:
  1. leases / accepts jobs that already contain a ``command``
  2. submits that command with ``sbatch --parsable``
  3. uploads the files listed in ``upload`` when the Slurm job finishes

It must not know about ECR scripts, scoring, metrics, or fingerprints.
Those belong to adapters and the runner.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ACTIVE = {"PENDING", "RUNNING", "COMPLETING", "REQUEUED", "SUSPENDED"}
HOME = Path(os.environ.get("SEEDGUARD_HOME", Path.home() / "seedguard"))


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def shell(*command: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=cwd or HOME,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def sbatch(command: list[str], *, cwd: Path | None = None) -> str:
    if not command:
        raise ValueError("job is missing a non-empty 'command'")
    result = shell("sbatch", "--parsable", *command, cwd=cwd)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "sbatch failed")
    return result.stdout.strip().split(";")[0]


def states(job_ids: list[str]) -> dict[str, str]:
    out = shell("sacct", "-j", ",".join(job_ids), "-X", "-n", "-P", "-o", "JobID,State")
    rows = (line.split("|") for line in out.stdout.splitlines())
    return {
        row[0].strip(): row[1].split()[0]
        for row in rows
        if len(row) > 1 and row[1].strip()
    }


def read_uploads(workdir: Path, names: list[str]) -> dict[str, str]:
    """Read result files for upload. Does not interpret or score them."""
    artifacts: dict[str, str] = {}
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = workdir / path
        if not path.is_file():
            raise FileNotFoundError(f"upload target missing: {path}")
        artifacts[Path(name).name] = path.read_text(encoding="utf-8")
    return artifacts


def submit(job: dict) -> tuple[str, Path]:
    command = job.get("command")
    if not isinstance(command, list) or not all(
        isinstance(part, str) for part in command
    ):
        raise ValueError("job['command'] must be a list of strings")
    workdir = Path(job.get("workdir") or HOME)
    workdir.mkdir(parents=True, exist_ok=True)
    slurm_id = sbatch(command, cwd=workdir)
    return slurm_id, workdir


class Agent:
    def __init__(self, api=None, token="", max_jobs=6, interval=30):
        self.api = api
        self.token = token
        self.max_jobs = max_jobs
        self.interval = interval
        self.inflight: dict[str, tuple[dict, Path]] = {}
        self.queue: list[dict] = []

    def call(self, path, payload=None):
        url = f"{self.api}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                body = response.read()
            return json.loads(body) if body else None
        except Exception as error:
            log(f"{url}: {error}")
            return None

    def next_job(self):
        if self.queue:
            return self.queue.pop(0)
        return self.call("/agent/jobs/lease", {}) if self.api else None

    def report(self, result: dict) -> None:
        if not self.api:
            print(json.dumps(result, indent=2))
            return
        if self.call(f"/agent/jobs/{result['job_id']}/result", result) is None:
            path = HOME / "results" / f"unsent_{result['job_id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            log(f"buffered to {path}")

    def start(self, job: dict) -> None:
        label = job.get("job_id") or job.get("mode") or "job"
        try:
            slurm_id, work = submit(job)
        except Exception as error:
            log(f"{label} not submitted: {error}")
            self.report(
                {"job_id": job.get("job_id"), "status": "failed", "error": str(error)}
            )
            return
        self.inflight[slurm_id] = (job, work)
        log(f"submitted {label} as {slurm_id}")

    def finish(self, slurm_id: str, state: str) -> None:
        job, work = self.inflight.pop(slurm_id)
        result = {
            "job_id": job.get("job_id"),
            "slurm_job_id": slurm_id,
            "state": state,
            "workdir": str(work),
            "mode": job.get("mode"),
        }
        try:
            if state != "COMPLETED":
                raise RuntimeError(f"slurm state {state}")
            uploads = list(job.get("upload") or [])
            result["artifacts"] = read_uploads(work, uploads) if uploads else {}
            result["status"] = "completed"
        except Exception as error:
            result["status"] = "failed"
            result["error"] = str(error)
        log(f"{slurm_id} {state} -> {result['status']}")
        self.report(result)

    def run(self, jobs=()):
        self.queue.extend(jobs)
        oneshot = bool(jobs)
        while True:
            while len(self.inflight) < self.max_jobs:
                job = self.next_job()
                if not job:
                    break
                self.start(job)
            if not self.inflight:
                if oneshot and not self.queue:
                    return 0
                time.sleep(self.interval)
                continue
            for slurm_id, state in states(list(self.inflight)).items():
                if state not in ACTIVE:
                    self.finish(slurm_id, state)
            if self.inflight:
                time.sleep(self.interval)


def main():
    parser = argparse.ArgumentParser(description="SeedGuard Slurm transport agent")
    parser.add_argument("--api")
    parser.add_argument("--token", default=os.environ.get("SEEDGUARD_TOKEN", ""))
    parser.add_argument("--max-jobs", type=int, default=6)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument(
        "--job", help="one job or a JSON list of jobs, instead of polling"
    )
    args = parser.parse_args()

    if not args.api and not args.job:
        parser.error("pass --api to poll, or --job to run jobs locally")

    jobs = json.loads(args.job) if args.job else []
    agent = Agent(args.api, args.token, args.max_jobs, args.interval)
    try:
        return agent.run([jobs] if isinstance(jobs, dict) else jobs)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
