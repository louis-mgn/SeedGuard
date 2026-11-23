"""Unit tests for the pure Option 2 decide() helper (no API, no Slurm)."""

from __future__ import annotations

import unittest

from src.scheduler.decide import decide, score_finished_job
from src.scheduler.stopping import StoppingConfig
from src.spec.schema import Spec


def _spec(**overrides):
    payload = {
        "adapter": "dummy",
        "backbone": "linear",
        "dataset": "synthetic",
        "hyperparameters": {"learning_rate": 0.05, "epochs": 3},
        "seeds": {"train": [1, 2, 3, 4, 5], "infer": [0], "split": 0},
        "metrics": ["mse", "r2"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


def _ok(seed: int, mse: float) -> dict:
    return {
        "train_seed": seed,
        "status": "completed",
        "metrics": {"0": {"mse": mse, "r2": 0.9}},
    }


def _fail(seed: int) -> dict:
    return {"train_seed": seed, "status": "failed", "error": "boom"}


class ScoreFinishedJobTests(unittest.TestCase):
    def test_ignores_failed(self):
        self.assertIsNone(score_finished_job(_fail(1), "mse"))

    def test_mean_over_infer(self):
        job = {
            "status": "completed",
            "metrics": {"0": {"mse": 0.2}, "1": {"mse": 0.4}},
        }
        self.assertAlmostEqual(score_finished_job(job, "mse"), 0.3)


class DecideNoStoppingTests(unittest.TestCase):
    def test_runs_all_remaining_once(self):
        decision = decide(_spec(), None, {})
        self.assertEqual(decision["action"], "run")
        self.assertEqual(decision["seeds"], [1, 2, 3, 4, 5])

    def test_stops_when_all_attempted(self):
        finished = {s: _ok(s, 0.1) for s in [1, 2, 3, 4, 5]}
        decision = decide(_spec(), None, finished)
        self.assertEqual(decision["action"], "stop")
        self.assertEqual(decision["info"]["reason"], "ran_all_listed_seeds")


class DecideAdaptiveTests(unittest.TestCase):
    def test_first_batch_uses_min_seeds(self):
        rule = {"min_seeds": 3, "max_seeds": 5, "batch_size": 2, "metric": "mse"}
        decision = decide(_spec(), rule, {})
        self.assertEqual(decision["action"], "run")
        self.assertEqual(decision["seeds"], [1, 2, 3])

    def test_stops_when_stable_after_min(self):
        rule = StoppingConfig(
            min_seeds=3, max_seeds=5, batch_size=2, stability_threshold=0.05
        )
        finished = {1: _ok(1, 0.25), 2: _ok(2, 0.25), 3: _ok(3, 0.25)}
        decision = decide(_spec(), rule, finished)
        self.assertEqual(decision["action"], "stop")
        self.assertEqual(decision["info"]["reason"], "scores_stable")

    def test_continues_when_unstable(self):
        rule = {
            "min_seeds": 2,
            "max_seeds": 5,
            "batch_size": 2,
            "stability_threshold": 0.05,
            "metric": "mse",
        }
        finished = {1: _ok(1, 0.1), 2: _ok(2, 0.5)}
        decision = decide(_spec(), rule, finished)
        self.assertEqual(decision["action"], "run")
        self.assertEqual(decision["seeds"], [3, 4])

    def test_failed_seeds_do_not_count_toward_min(self):
        """Two failures must not look like 'enough completed seeds'."""
        rule = {
            "min_seeds": 2,
            "max_seeds": 5,
            "batch_size": 2,
            "stability_threshold": 0.05,
            "metric": "mse",
        }
        finished = {1: _fail(1), 2: _fail(2)}
        decision = decide(_spec(), rule, finished)
        self.assertEqual(decision["action"], "run")
        self.assertEqual(decision["info"]["completed_seeds"], [])
        self.assertEqual(decision["seeds"], [3, 4])

    def test_failed_seed_not_relaunched(self):
        rule = {"min_seeds": 3, "max_seeds": 5, "batch_size": 2, "metric": "mse"}
        finished = {1: _fail(1)}
        decision = decide(_spec(), rule, finished)
        self.assertEqual(decision["action"], "run")
        self.assertNotIn(1, decision["seeds"])
        self.assertEqual(decision["seeds"], [2, 3])

    def test_dict_rule_metric_overrides_spec_default(self):
        rule = {
            "min_seeds": 2,
            "max_seeds": 2,
            "batch_size": 2,
            "metric": "r2",
            "stability_threshold": 0.05,
        }
        finished = {
            1: {
                "status": "completed",
                "metrics": {"0": {"mse": 0.9, "r2": 0.5}},
            },
            2: {
                "status": "completed",
                "metrics": {"0": {"mse": 0.1, "r2": 0.5}},
            },
        }
        # mse would be unstable; r2 is stable -> stop because metric is r2
        decision = decide(_spec(), rule, finished)
        self.assertEqual(decision["action"], "stop")
        self.assertEqual(decision["info"]["metric"], "r2")


if __name__ == "__main__":
    unittest.main()
