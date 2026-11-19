"""Step 4: experiment loop + local process backend (no Slurm, no Azure DB)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.option2_agent import ApiClient, Option2Agent
from src.scheduler.backends.process import LocalProcessBackend
from src.scheduler.experiment import run_experiment
from src.spec.schema import Spec


def _spec(**overrides):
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


class ExperimentLoopTests(unittest.TestCase):
    def test_run_all_seeds_via_process_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = LocalProcessBackend(workdir=tmp)
            summary = run_experiment(
                _spec(),
                backend,
                stopping=None,
                out_dir=Path(tmp) / "results",
            )
            self.assertEqual(sorted(summary["jobs"]), [1, 2, 3])
            self.assertTrue(
                all(job["status"] == "completed" for job in summary["jobs"].values())
            )
            self.assertEqual(summary["stop_info"]["reason"], "ran_all_listed_seeds")
            self.assertTrue((Path(tmp) / "results" / "seed1.json").is_file())

    def test_adaptive_stop_with_decide(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = LocalProcessBackend(workdir=tmp)
            stopping = {
                "metric": "mse",
                "min_seeds": 2,
                "max_seeds": 3,
                "batch_size": 2,
                "stability_threshold": 1.0,  # very loose -> stop as soon as min reached
            }
            summary = run_experiment(_spec(), backend, stopping=stopping)
            self.assertGreaterEqual(len(summary["jobs"]), 2)
            self.assertLessEqual(len(summary["jobs"]), 3)
            self.assertTrue(summary["stopped"])


class Option2AgentTests(unittest.TestCase):
    def test_run_one_posts_jobs_decisions_complete(self):
        posts: list[tuple[str, dict]] = []

        class FakeApi(ApiClient):
            def __init__(self):
                pass

            def request(self, method, path, payload=None):
                posts.append((path, payload or {}))
                if path.endswith("/heartbeat"):
                    return {"cancel": False, "lease_expires_at": "x"}
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            lease = {
                "experiment_id": "00000000-0000-0000-0000-000000000001",
                "spec": _spec().model_dump(mode="json"),
                "stopping": {
                    "metric": "mse",
                    "min_seeds": 2,
                    "max_seeds": 2,
                    "batch_size": 2,
                    "stability_threshold": 1.0,
                },
                "resources": None,
            }
            agent = Option2Agent(
                FakeApi(),
                agent_id="test",
                adapters=["dummy"],
                backend_kind="local",
                workdir=Path(tmp),
                project_dir=Path.cwd(),
                image_map={},
            )
            summary = agent.run_one(lease)
            self.assertTrue(summary["stopped"])
            paths = [p for p, _ in posts]
            self.assertTrue(any(p.endswith("/jobs") for p in paths))
            self.assertTrue(any(p.endswith("/decisions") for p in paths))
            self.assertTrue(any(p.endswith("/complete") for p in paths))
            complete_payload = [body for p, body in posts if p.endswith("/complete")][
                -1
            ]
            self.assertEqual(complete_payload["status"], "completed")


if __name__ == "__main__":
    unittest.main()
