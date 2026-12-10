from __future__ import annotations

import argparse
import getpass
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.scheduler.backends.base import ExperimentCancelled, ShouldStop
from src.scheduler.backends.process import LocalProcessBackend
from src.scheduler.backends.slurm import SlurmBackend
from src.scheduler.experiment import run_experiment
from src.spec.checkpoints import from_glob
from src.spec.schema import Spec


def default_agent_id() -> str:
    return f"{getpass.getuser()}@{socket.gethostname()}"


def log(message: str) -> None:
    """Timestamped stdout line (survives nohup / tmux redirection)."""
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


class LeaseLost(Exception):
    """The API no longer recognises this agent as the experiment's lease holder."""


class LeaseKeeper(threading.Thread):
    """Heartbeats in the background so the lease outlives long Slurm batches.

    Sets ``cancelled`` when the API reports ``cancel_requested`` and ``lost``
    when the API answers 409 (lease expired or taken by another agent).
    """

    def __init__(
        self, api: "ApiClient", experiment_id: str, agent_id: str, interval: float
    ):
        super().__init__(daemon=True, name=f"lease-{experiment_id[:8]}")
        self.api = api
        self.experiment_id = experiment_id
        self.agent_id = agent_id
        self.interval = interval
        self.cancelled = threading.Event()
        self.lost = threading.Event()
        self._stop = threading.Event()

    def beat(self) -> None:
        try:
            hb = self.api.request(
                "POST",
                f"/agent/experiments/{self.experiment_id}/heartbeat",
                {"agent_id": self.agent_id},
            )
        except RuntimeError as error:
            if "-> 409" in str(error):
                self.lost.set()
            log(f"heartbeat failed for {self.experiment_id}: {error}")
            return
        except OSError as error:  # network blip; the next beat may succeed
            log(f"heartbeat failed for {self.experiment_id}: {error}")
            return
        if hb and hb.get("cancel"):
            self.cancelled.set()

    def run(self) -> None:
        while not self._stop.wait(self.interval):
            self.beat()
            if self.lost.is_set():
                return

    def stop(self) -> None:
        self._stop.set()


class ApiClient:
    """Thin HTTP client for agent routes (Bearer auth, JSON bodies)."""

    def __init__(self, base_url: str, token: str, timeout: int = 60, retries: int = 10):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Call ``base_url + path``. Returns ``None`` on HTTP 204 (empty lease queue).

        Connection errors and 5xx responses are retried with exponential backoff.
        """
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        for attempt in range(1, self.retries + 1):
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
                if error.code < 500 or attempt == self.retries:
                    raise RuntimeError(
                        f"{method} {url} -> {error.code}: {detail}"
                    ) from error
            except OSError:
                if attempt == self.retries:
                    raise
            log(f"{method} {path} failed (attempt {attempt}), retrying")
            time.sleep(min(2**attempt, 60))


def parse_image_map(values: list[str], flag: str = "--image") -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"{flag} must look like name=path, got {raw!r}")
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
    should_stop: ShouldStop | None = None,
    max_parallel: int = 0,
):
    """Construct the execution backend for one leased experiment.

    ``local`` — laptop smoke: ``python -m runner.run`` as subprocesses.
    ``slurm`` — cluster: one ``sbatch`` per seed running the runner inside ``.sif``.
    ``workdir`` is already the per-experiment directory.
    """
    if kind == "local":
        return LocalProcessBackend(workdir=workdir, should_stop=should_stop)

    sif = image_map.get(adapter)
    if not sif:
        raise RuntimeError(
            f"No --image for adapter {adapter!r}. Pass --image {adapter}=/path/to.sif"
        )
    resources = resources or {}
    gpus = resources.get("gpus", 1)
    # Map API ``resources`` JSON into sbatch flags; fall back to a small GPU job.
    sbatch_args = []
    if gpus:
        sbatch_args.append(f"--gres=gpu:{gpus}")
    if "mem" in resources:
        sbatch_args.append(f"--mem={resources['mem']}")
    if "time" in resources:
        sbatch_args.append(f"--time={resources['time']}")
    if not sbatch_args:
        sbatch_args = ["--gres=gpu:1", "--mem=8G", "--time=01:00:00"]

    return SlurmBackend(
        workdir=workdir,
        project_dir=project_dir,
        sif=sif,
        sbatch_args=sbatch_args,
        nv=bool(gpus),
        binds=[f"{project_dir}:{project_dir}"] if project_dir else [],
        env={"PYTHONPATH": str(project_dir)} if project_dir else {},
        experiment_id=experiment_id,
        should_stop=should_stop,
        max_parallel=max_parallel,
    )


class SlurmAgent:
    """Lease → run_experiment → post results loop."""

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
        checkpoint_globs: dict[str, str] | None = None,
        poll_seconds: int = 15,
        heartbeat_seconds: float = 60,
        max_parallel: int = 0,
    ):
        self.api = api
        self.agent_id = agent_id
        self.adapters = adapters  # adapters this agent is willing to run
        self.backend_kind = backend_kind
        self.workdir = workdir
        self.project_dir = project_dir
        self.image_map = image_map
        self.checkpoint_globs = checkpoint_globs or {}
        self.poll_seconds = poll_seconds
        self.heartbeat_seconds = (
            heartbeat_seconds  # must stay well under the 15 min lease
        )
        self.max_parallel = max_parallel
        self.workdir.mkdir(parents=True, exist_ok=True)

    def lease(self) -> dict[str, Any] | None:
        """Ask the API for the next queued experiment matching ``self.adapters``."""
        return self.api.request(
            "POST",
            "/agent/experiments/lease",
            {
                "agent_id": self.agent_id,
                "adapters": self.adapters,
                "checkpoints": {
                    adapter: from_glob(pattern)
                    for adapter, pattern in self.checkpoint_globs.items()
                    # techniquely, should rather be name, path than adapter, pattern no ? 
                },
            },
        )

    def run_one(self, lease: dict[str, Any]) -> dict[str, Any] | None:
        """Execute a single leased experiment and mark it complete/cancelled/failed.

        Returns the run summary, or ``None`` if cancelled or the lease was lost.
        """
        experiment_id = lease["experiment_id"]
        spec = Spec.model_validate(lease["spec"])
        stopping = lease.get("stopping") or None  # {} from the DB means "no rule"
        resources = lease.get("resources")
        exp_dir = self.workdir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Resume: results a previous holder already stored count toward decide().
        finished: dict[int, dict[str, Any]] = {}
        next_attempt: dict[int, int] = {}
        for job in lease.get("jobs") or []:
            seed = int(job["train_seed"])
            finished[seed] = job["result"]
            next_attempt[seed] = int(job["attempt"]) + 1
        if finished:
            log(f"{experiment_id} resuming with stored seeds {sorted(finished)}")

        keeper = LeaseKeeper(
            self.api, experiment_id, self.agent_id, self.heartbeat_seconds
        )
        try:
            backend = build_backend(
                self.backend_kind,
                workdir=exp_dir,
                project_dir=self.project_dir,
                image_map=self.image_map,
                adapter=spec.adapter,
                experiment_id=experiment_id,
                resources=resources,
                should_stop=keeper.cancelled.is_set,
                max_parallel=self.max_parallel,
            )
        except Exception as error:
            log(f"{experiment_id} -> failed ({error})")
            _ = self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/complete",
                {"status": "failed", "stop_info": {"reason": str(error)}},
            )
            return None

        def on_seed_done(seed: int, result: dict[str, Any]) -> None:
            # Persist each seed as soon as it finishes (not only at the end).
            print(f'call on_seed_done : {result}')
            #also add agent_id in the api request !! so that i can store it... 
            _ = self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/jobs",
                {
                    "train_seed": seed,
                    "attempt": next_attempt.get(seed, 1),
                    "result": result,
                },
            )
            log(f"{experiment_id} seed {seed} -> {result.get('status')}")

        def on_decision(decision: dict[str, Any]) -> None:
            # Audit trail for decide(); also a cheap point to notice cancel / lost lease.
            if keeper.lost.is_set():
                raise LeaseLost(experiment_id)
            if keeper.cancelled.is_set():
                raise ExperimentCancelled(experiment_id)
            _ = self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/decisions",
                {"payload": decision},
            )

        def complete(status: str, stop_info: dict[str, Any] | None) -> None:
            _ = self.api.request(
                "POST",
                f"/agent/experiments/{experiment_id}/complete",
                {"status": status, "stop_info": stop_info},
            )

        log(f"running experiment {experiment_id} adapter={spec.adapter}")
        keeper.beat()  # surface a cancel issued while the experiment was queued
        keeper.start()
        try:
            summary = run_experiment(
                spec,
                backend,
                stopping=stopping,
                finished=finished,
                on_seed_done=on_seed_done,
                on_decision=on_decision,
                out_dir=exp_dir / "results",
            )
        except ExperimentCancelled as reason:
            complete("cancelled", {"reason": "cancel_requested", "detail": str(reason)})
            log(f"{experiment_id} -> cancelled")
            return None
        except LeaseLost:
            # Leave Slurm jobs running: the next holder adopts them by job name.
            log(f"{experiment_id} lease lost; stopping without completing")
            return None
        finally:
            keeper.stop()

        status = "completed"
        if summary["jobs"] and all(
            job.get("status") == "failed" for job in summary["jobs"].values()
        ):
            status = "failed"
        complete(status, summary.get("stop_info"))
        log(f"{experiment_id} -> {status} ({summary.get('stop_info')})")
        return summary

    def run(self, *, once: bool = False) -> int:
        """Poll for leases forever, or process at most one if ``once`` is set."""
        while True:
            try:
                lease = self.lease()
            except (OSError, RuntimeError) as error:
                if once:
                    raise
                log(f"lease failed ({error})")
                time.sleep(self.poll_seconds)
                continue
            if lease is None:
                if once:
                    log("no experiment to lease")
                    return 0
                time.sleep(self.poll_seconds)
                continue
            _ = self.run_one(lease)
            if once:
                return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SeedGuard experiment agent")
    _ = parser.add_argument("--api", required=True, help="API base URL")
    _ = parser.add_argument(
        "--token",
        default=os.environ.get("SEEDGUARD_AGENT_TOKEN", ""),
        help="Bearer token (or SEEDGUARD_AGENT_TOKEN)",
    )
    _ = parser.add_argument("--agent-id", default=default_agent_id())
    _ = parser.add_argument(
        "--adapters",
        default="dummy",
        help="Comma-separated adapters this agent can run",
    )
    _ = parser.add_argument(
        "--backend",
        choices=("local", "slurm"),
        default="local",
        help="local = runner subprocess; slurm = sbatch + singularity",
    )
    _ = parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Adapter image map, e.g. --image dummy=/path/dummy.sif (repeatable)",
    )
    _ = parser.add_argument(
        "--checkpoints",
        action="append",
        default=[],
        help="Checkpoint layout glob, e.g. --checkpoints 'ecr=~/ecr/runs/*/save'",
    )
    _ = parser.add_argument("--workdir", default="artifacts/agent-runs")
    _ = parser.add_argument(
        "--project-dir",
        default=None,
        help="SeedGuard checkout visible to Slurm nodes; omit when the image carries the code",
    )
    _ = parser.add_argument("--poll-seconds", type=int, default=15)
    _ = parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=60,
        help="Lease heartbeat interval while an experiment runs (lease lasts 15 min)",
    )
    _ = parser.add_argument(
        "--max-parallel",
        type=int,
        default=0,
        help="Max concurrent Slurm jobs per experiment (0 = whole batch at once)",
    )
    _ = parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one leased experiment (or exit if queue empty)",
    )
    _ = parser.add_argument(
        "--lease-file",
        help="Offline mode: run one experiment from a lease JSON file (skips API lease)",
    )
    args = parser.parse_args(argv)

    if not args.token and not args.lease_file:
        parser.error("pass --token or set SEEDGUARD_AGENT_TOKEN")

    image_map = parse_image_map(args.image)
    api = ApiClient(args.api, args.token)
    agent = SlurmAgent(
        api,
        agent_id=args.agent_id,
        adapters=[a.strip() for a in args.adapters.split(",") if a.strip()],
        backend_kind=args.backend,
        workdir=Path(args.workdir),
        project_dir=Path(args.project_dir).resolve() if args.project_dir else None,
        image_map=image_map,
        checkpoint_globs=parse_image_map(args.checkpoints, "--checkpoints"),
        poll_seconds=args.poll_seconds,
        heartbeat_seconds=args.heartbeat_seconds,
        max_parallel=args.max_parallel,
    )

    try:
        if args.lease_file:
            lease = json.loads(Path(args.lease_file).read_text(encoding="utf-8"))
            _ = agent.run_one(lease)
            return 0
        return agent.run(once=args.once)
    except KeyboardInterrupt:
        log("interrupted")
        return 0


if __name__ == "__main__":
    sys.exit(main())
