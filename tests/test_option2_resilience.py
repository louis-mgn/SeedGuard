"""Lease keep-alive, cancel, resume and Slurm adoption (no cluster, no DB)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from agent.option2_agent import ApiClient, Option2Agent
from src.scheduler.backends.base import ExperimentCancelled, frozen_spec_dict
from src.scheduler.backends.slurm import SlurmBackend
from src.spec.schema import Spec

EXP_ID = "abcdef12-0000-0000-0000-000000000000"


def _spec(**overrides) -> Spec:
    payload = {
        "adapter": "dummy",
        "backbone": "linear",
        "dataset": "synthetic",
        "hyperparameters": {"learning_rate": 0.05, "epochs": 3, "infer_noise": 0.0},
        "seeds": {"train": [1, 2, 3], "infer": [1], "split": 0},
        "metrics": ["mse"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


def _done(args: list[str], stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args, 0, stdout, "")


class FakeSlurm(SlurmBackend):
    """Replaces sbatch/squeue/sacct/scancel; a job "finishes" on the next poll."""

    def __init__(self, workdir: Path, **kwargs):
        super().__init__(
            workdir=workdir,
            project_dir=workdir,
            sif="dummy.sif",
            poll_seconds=0,
            experiment_id=EXP_ID,
            **kwargs,
        )
        self.calls: list[list[str]] = []
        self.queue: dict[str, int] = {}  # job id -> seed
        self.named: dict[str, str] = {}  # job name -> id left by a previous agent
        self.next_id = 100
        self.max_queued = 0
        self.cancelled: list[str] = []

    def _sh(self, args, *, input_text=None):
        self.calls.append(args)
        if args[0] == "sbatch":
            job_id = str(self.next_id)
            self.next_id += 1
            self.queue[job_id] = int(Path(args[-1]).stem.removeprefix("seed"))
            return _done(args, f"{job_id}\n")
        if args[0] == "squeue" and "-n" in args:
            return _done(args, self.named.get(args[args.index("-n") + 1], ""))
        if args[0] == "squeue":
            self.max_queued = max(self.max_queued, len(self.queue))
            for job_id, seed in list(self.queue.items()):
                out = self.workdir / "jobs" / f"seed{seed}.json"
                out.write_text(json.dumps({"train_seed": seed, "status": "completed"}))
                del self.queue[job_id]
            return _done(args)
        if args[0] == "sacct":
            return _done(args, "COMPLETED|node1\n")
        if args[0] == "scancel":
            self.cancelled.extend(args[1:])
            return _done(args)
        raise AssertionError(f"unexpected command {args}")

    def submitted(self) -> int:
        return sum(1 for call in self.calls if call[0] == "sbatch")


class SlurmBackendTests(unittest.TestCase):
    def test_runs_batch_and_records_slurm_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = FakeSlurm(Path(tmp))
            jobs = backend.run_batch(_spec(), [1, 2])
            self.assertEqual(sorted(jobs), [1, 2])
            self.assertEqual(jobs[1]["status"], "completed")
            self.assertEqual(jobs[1]["slurm"]["state"], "COMPLETED")
            self.assertIn(
                "sg-abcdef12-seed1", (Path(tmp) / "jobs" / "seed1.sbatch").read_text()
            )

    def test_max_parallel_limits_queued_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = FakeSlurm(Path(tmp), max_parallel=1)
            jobs = backend.run_batch(_spec(), [1, 2, 3])
            self.assertEqual(sorted(jobs), [1, 2, 3])
            self.assertEqual(backend.max_queued, 1)

    def test_cancel_scancels_pending_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = FakeSlurm(Path(tmp), should_stop=lambda: True)
            with self.assertRaises(ExperimentCancelled):
                backend.run_batch(_spec(), [1, 2])
            self.assertEqual(sorted(backend.cancelled), ["100", "101"])

    def test_adopts_job_left_by_previous_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = FakeSlurm(Path(tmp))
            backend.named["sg-abcdef12-seed1"] = "77"
            backend.queue["77"] = 1
            jobs = backend.run_batch(_spec(), [1])
            self.assertEqual(jobs[1]["status"], "completed")
            self.assertEqual(backend.submitted(), 0)

    def test_reuses_unposted_result_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = FakeSlurm(Path(tmp))
            (Path(tmp) / "jobs").mkdir()
            (Path(tmp) / "jobs" / "seed2.json").write_text(
                json.dumps({"train_seed": 2, "status": "completed", "from": "before"})
            )
            jobs = backend.run_batch(_spec(), [2])
            self.assertEqual(jobs[2]["from"], "before")
            self.assertEqual(backend.submitted(), 0)


class FakeApi(ApiClient):
    def __init__(self, *, cancel: bool = False):
        self.posts: list[tuple[str, dict]] = []
        self.cancel = cancel

    def request(self, method, path, payload=None):
        self.posts.append((path, payload or {}))
        if path.endswith("/heartbeat"):
            return {"cancel": self.cancel, "lease_expires_at": "x"}
        return {"ok": True}

    def bodies(self, suffix: str) -> list[dict]:
        return [body for path, body in self.posts if path.endswith(suffix)]


def _agent(api: FakeApi, workdir: Path) -> Option2Agent:
    return Option2Agent(
        api,
        agent_id="test",
        adapters=["dummy"],
        backend_kind="local",
        workdir=workdir,
        project_dir=Path.cwd(),
        image_map={},
        heartbeat_seconds=3600,
    )


class AgentResilienceTests(unittest.TestCase):
    def test_resume_skips_stored_seeds(self):
        api = FakeApi()
        lease = {
            "experiment_id": EXP_ID,
            "spec": _spec().model_dump(mode="json"),
            "stopping": {},
            "resources": {},
            "jobs": [
                {
                    "train_seed": 1,
                    "attempt": 1,
                    "status": "completed",
                    "result": {
                        "train_seed": 1,
                        "status": "completed",
                        "metrics": {"1": {"mse": 0.1}},
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary = _agent(api, Path(tmp)).run_one(lease)
        self.assertEqual(sorted(summary["jobs"]), [1, 2, 3])
        self.assertEqual(
            sorted(body["train_seed"] for body in api.bodies("/jobs")), [2, 3]
        )
        self.assertEqual(api.bodies("/complete")[-1]["status"], "completed")

    def test_cancel_before_start_completes_as_cancelled(self):
        api = FakeApi(cancel=True)
        lease = {
            "experiment_id": EXP_ID,
            "spec": _spec().model_dump(mode="json"),
            "stopping": None,
            "resources": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(_agent(api, Path(tmp)).run_one(lease))
        self.assertEqual(api.bodies("/jobs"), [])
        self.assertEqual(api.bodies("/complete")[-1]["status"], "cancelled")


class SpecStoppingTests(unittest.TestCase):
    def test_stopping_metric_must_be_measured(self):
        with self.assertRaises(ValidationError):
            _spec(stopping={"metric": "mae"})

    def test_max_below_min_rejected(self):
        with self.assertRaises(ValidationError):
            _spec(stopping={"min_seeds": 3, "max_seeds": 2})

    def test_frozen_spec_drops_stopping(self):
        spec = _spec(stopping={"metric": "mse", "min_seeds": 2})
        frozen = frozen_spec_dict(spec)
        self.assertNotIn("stopping", frozen)
        self.assertNotIn("data_path", frozen)


if __name__ == "__main__":
    unittest.main()
