"""Tests for Case-1 scheduler stopping rules and the local backend."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.scheduler.backends.local import run_local_experiment, score_job
from src.scheduler.stopping import StoppingConfig, next_batch, should_stop_sampling
from src.spec.schema import Spec


def _spec(**overrides):
    payload = {
        "adapter": "dummy",
        "backbone": "linear",
        "dataset": "synthetic",
        "hyperparameters": {"learning_rate": 0.05, "epochs": 3, "infer_noise": 0.0},
        "seeds": {"train": [1, 2, 3, 4, 8], "infer": [1, 2], "split": 0},
        "metrics": ["mse", "r2"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


class StoppingRuleTests(unittest.TestCase):
    def test_next_batch_starts_with_min_seeds(self):
        cfg = StoppingConfig(min_seeds=2, batch_size=2, max_seeds=5)
        self.assertEqual(next_batch([1, 2, 3, 4, 8], [], cfg), [1, 2])

    def test_next_batch_respects_already_run_and_cap(self):
        cfg = StoppingConfig(min_seeds=2, batch_size=2, max_seeds=3)
        self.assertEqual(next_batch([1, 2, 3, 4], [1, 2], cfg), [3])

    def test_stop_when_max_seeds_reached(self):
        cfg = StoppingConfig(min_seeds=2, max_seeds=2, batch_size=2)
        stop, info = should_stop_sampling([0.1, 0.9], 2, 5, cfg)
        self.assertTrue(stop)
        self.assertEqual(info["reason"], "reached_max_seeds")

    def test_stop_when_scores_stable(self):
        cfg = StoppingConfig(min_seeds=2, max_seeds=5, stability_threshold=0.05)
        stop, info = should_stop_sampling([0.5, 0.5, 0.5], 3, 5, cfg)
        self.assertTrue(stop)
        self.assertEqual(info["reason"], "scores_stable")
        self.assertTrue(info["stable"])

    def test_continue_when_scores_unstable(self):
        cfg = StoppingConfig(min_seeds=2, max_seeds=5, stability_threshold=0.05)
        stop, info = should_stop_sampling([0.1, 0.2, 0.3], 3, 5, cfg)
        self.assertFalse(stop)
        self.assertEqual(info["reason"], "scores_unstable")


class LocalBackendTests(unittest.TestCase):
    def test_score_job_averages_infer_metrics(self):
        job = {
            "status": "completed",
            "metrics": {
                "1": {"mse": 0.2},
                "2": {"mse": 0.4},
            },
        }
        self.assertAlmostEqual(score_job(job, "mse"), 0.3)

    def test_run_all_seeds_without_stopping_config(self):
        from src.adapters.dummy.executor import DummyAdapter

        spec = _spec()
        adapter = DummyAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_local_experiment(adapter, spec, tmp, stopping=None)
            self.assertEqual(summary["seeds_run"], [1, 2, 3, 4, 8])
            self.assertEqual(summary["stop_info"]["reason"], "ran_all_listed_seeds")
            for seed in summary["seeds_run"]:
                self.assertTrue((Path(tmp) / f"seed{seed}.json").is_file())
                self.assertEqual(summary["jobs"][seed]["status"], "completed")

    def test_adaptive_stops_early_when_stable(self):
        """Mock run_job so we control scores without long training."""
        spec = _spec()

        def fake_run_job(_adapter, _spec, train_seed):
            # Identical mse for every seed -> stability stops after min_seeds.
            return {
                "train_seed": train_seed,
                "status": "completed",
                "checkpoint_hash": f"h{train_seed}",
                "metrics": {
                    "1": {"mse": 0.25, "r2": 0.9},
                    "2": {"mse": 0.25, "r2": 0.9},
                },
            }

        cfg = StoppingConfig(
            min_seeds=2, max_seeds=5, batch_size=2, stability_threshold=0.05
        )
        with patch("src.scheduler.backends.local.run_job", side_effect=fake_run_job):
            with tempfile.TemporaryDirectory() as tmp:
                summary = run_local_experiment(
                    adapter=object(),  # unused by fake_run_job
                    spec=spec,
                    out_dir=tmp,
                    stopping=cfg,
                    metric="mse",
                )

        self.assertEqual(summary["seeds_run"], [1, 2])
        self.assertEqual(summary["stop_info"]["reason"], "scores_stable")
        self.assertTrue(summary["stopped"])


if __name__ == "__main__":
    unittest.main()
