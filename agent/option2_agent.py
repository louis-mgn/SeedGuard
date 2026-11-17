"""Option 2 agent: lease whole experiments, run decide() + a backend, post results.

Does not import adapters. Leaves ``agent/slurm_agent.py`` (ECR-specific) unchanged.

Examples:
  poetry run python -m agent.option2_agent ^
    --api http://127.0.0.1:8000 --token %SEEDGUARD_AGENT_TOKEN% ^
    --backend local --workdir artifacts/agent-runs --once

  python -m agent.option2_agent --api https://... --token ... ^
    --backend slurm --image dummy=/path/dummy.sif --workdir ~/sg-runs --once
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.scheduler.backends.process import LocalProcessBackend
from src.scheduler.backends.slurm import SlurmBackend
from src.scheduler.experiment import run_experiment
from src.spec.schema import Spec


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


class ApiClient:
    def __init__(self, base_url: str, token: str, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                if response.status == 204:
                    return None
                body = response.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as error:
            if error.code == 204:
                return None
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{method} {url} -> {error.code}: {detail}") from error


def parse_image_map(values: list[str]) -> dict[str, str]:
    """Parse repeated --image dummy=/path/dummy.sif flags."""
    mapping: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"--image must look like name=path, got {raw!r}")
        name, path = raw.split("=", 1)
        mapping[name.strip()] = path.strip()
    return mapping


def build_backend(
    kind: str,
    *,
    workdir: Path,
    project_dir: Path,
    image_map: dict[str, str],
    adapter: str,
    experiment_id: str,
    resources: dict[str, Any] | None,
):
    if kind == "local":
        return LocalProcessBackend(workdir=workdir)

    sif = image_map.get(adapter)
    if not sif:
        raise RuntimeError(
            f"No --image for adapter {adapter!r}. Pass --image {adapter}=/path/to.sif"
        )
    resources = resources or {}
    sbatch_args = []
    if "gpus" in resources:
        sbatch_args.append(f"--gres=gpu:{resources['gpus']}")
    if "mem" in resources:
        sbatch_args.append(f"--mem={resources['mem']}")
    if "time" in resources:
        sbatch_args.append(f"--time={resources['time']}")
    if not sbatch_args:
        sbatch_args = ["--gres=gpu:1", "--mem=8G", "--time=01:00:00"]

    return SlurmBackend(
        workdir=workdir / experiment_id,
        project_dir=project_dir,
        sif=sif,
        sbatch_args=sbatch_args,
        binds=[f"{project_dir}:{project_dir}"],
        env={"PYTHONPATH": str(project_dir)},
        experiment_id=experiment_id,
    )


class Option2Agent:
    def __init__(
        self,
        api: ApiClient,
        *,
        agent_id: str,
        adapters: list[str],
        backend_kind: str,
        workdir: Path,
        project_dir: Path,
        image_map: dict[str, str],
        poll_seconds: int = 15,
    ):
        self.api = api
        self.agent_id = agent_id
        self.adapters = adapters
        self.backend_kind = backend_kind
        self.workdir = workdir
        self.project_dir = project_dir
        self.image_map = image_map
        self.poll_seconds = poll_seconds
        self.workdir.mkdir(parents=True, exist_ok=True)

    def lease(self) -> dict[str, Any] | None:
        return self.api.request(
            "POST",
            "/agent/experiments/lease",
            {"agent_id": self.agent_id, "adapters": self.adapters},
        )

    def run_one(self, lease: dict[str, Any]) -> dict[str, Any]:
        experiment_id = lease["experiment_id"]
        spec = Spec.model_validate(lease["spec"])
        stopping = lease.get("stopping")
        resources = lease.get("resources")
        exp_dir = self.workdir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        backend = build_backend(
            self.backend_kind,
            workdir=exp_dir,
            project_dir=self.project_dir,
            image_map=self.image_map,
            adapter=spec.adapter,
            experiment_id=experiment_id,
            resources=resources,
        )

        def on_seed_done(seed: int, result: dict[str, Any]) -> None:
            self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/jobs",
                {"train_seed": seed, "attempt": 1, "result": result},
            )
            log(f"{experiment_id} seed {seed} -> {result.get('status')}")

        def on_decision(decision: dict[str, Any]) -> None:
            self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/decisions",
                {"payload": decision},
            )
            hb = self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/heartbeat",
                {"agent_id": self.agent_id},
            )
            if hb and hb.get("cancel"):
                raise KeyboardInterrupt(f"cancel requested for {experiment_id}")

        log(f"running experiment {experiment_id} adapter={spec.adapter}")
        try:
            summary = run_experiment(
                spec,
                backend,
                stopping=stopping,
                on_seed_done=on_seed_done,
                on_decision=on_decision,
                out_dir=exp_dir / "results",
            )
            status = "completed"
            if any(job.get("status") == "failed" for job in summary["jobs"].values()):
                # Still completed the loop; mark failed only if every job failed.
                if all(job.get("status") == "failed" for job in summary["jobs"].values()):
                    status = "failed"
            self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/complete",
                {"status": status, "stop_info": summary.get("stop_info")},
            )
            log(f"{experiment_id} -> {status} ({summary.get('stop_info')})")
            return summary
        except KeyboardInterrupt:
            self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/complete",
                {"status": "cancelled", "stop_info": {"reason": "cancel_requested"}},
            )
            raise

    def run(self, *, once: bool = False) -> int:
        while True:
            lease = self.lease()
            if lease is None:
                if once:
                    log("no experiment to lease")
                    return 0
                time.sleep(self.poll_seconds)
                continue
            self.run_one(lease)
            if once:
                return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SeedGuard Option 2 experiment agent")
    parser.add_argument("--api", required=True, help="API base URL")
    parser.add_argument(
        "--token",
        default=os.environ.get("SEEDGUARD_AGENT_TOKEN", ""),
        help="Bearer token (or SEEDGUARD_AGENT_TOKEN)",
    )
    parser.add_argument("--agent-id", default=os.environ.get("COMPUTERNAME", "agent-1"))
    parser.add_argument(
        "--adapters",
        default="dummy",
        help="Comma-separated adapters this agent can run",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "slurm"),
        default="local",
        help="local = runner subprocess; slurm = sbatch + singularity",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Adapter image map, e.g. --image dummy=/path/dummy.sif (repeatable)",
    )
    parser.add_argument("--workdir", default="artifacts/agent-runs")
    parser.add_argument(
        "--project-dir",
        default=".",
        help="SeedGuard checkout path visible to Slurm nodes",
    )
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one leased experiment (or exit if queue empty)",
    )
    parser.add_argument(
        "--lease-file",
        help="Offline mode: run one experiment from a lease JSON file (skips API lease)",
    )
    args = parser.parse_args(argv)

    if not args.token and not args.lease_file:
        parser.error("pass --token or set SEEDGUARD_AGENT_TOKEN")

    image_map = parse_image_map(args.image)
    api = ApiClient(args.api, args.token)
    agent = Option2Agent(
        api,
        agent_id=args.agent_id,
        adapters=[a.strip() for a in args.adapters.split(",") if a.strip()],
        backend_kind=args.backend,
        workdir=Path(args.workdir),
        project_dir=Path(args.project_dir).resolve(),
        image_map=image_map,
        poll_seconds=args.poll_seconds,
    )

    try:
        if args.lease_file:
            lease = json.loads(Path(args.lease_file).read_text(encoding="utf-8"))
            agent.run_one(lease)
            return 0
        return agent.run(once=args.once)
    except KeyboardInterrupt:
        log("interrupted")
        return 0


if __name__ == "__main__":
    sys.exit(main())
