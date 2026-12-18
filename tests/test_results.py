import json
import unittest
from statistics import stdev

from src.results import ExperimentResult


def job(unit, status="completed", **metrics):
    record = {"train_seed": unit, "split_seed": 0, "status": status}
    if status == "completed":
        record["metrics"] = {str(s): v for s, v in metrics.items()}
    else:
        record["error"] = "Traceback...\nValueError: boom"
    return record


class StatusTests(unittest.TestCase):
    def test_statuses(self):
        cases = {
            "not_started": ([], None),
            "completed": ([job(1, a=1.0), job(2, a=1.0)], None),
            "failed": ([job(1, "failed"), job(2, "failed")], None),
            "partial": ([job(1, a=1.0), job(2, "failed")], None),
            "running": ([job(1, a=1.0)], 3),
        }
        for expected_status, (jobs, expected) in cases.items():
            self.assertEqual(
                ExperimentResult("x", jobs, expected).status, expected_status
            )

    def test_progress_counts_both_outcomes(self):
        result = ExperimentResult("x", [job(1, a=1.0), job(2, "failed")], 4)
        self.assertEqual(result.progress, {"total": 4, "completed": 1, "failed": 1})


class ShapeTests(unittest.TestCase):
    def setUp(self):
        self.result = ExperimentResult(
            "x",
            [
                job(
                    1, **{"1": {"mse": 0.10, "r2": 0.9}, "2": {"mse": 0.20, "r2": 0.9}}
                ),
                job(
                    2, **{"1": {"mse": 0.30, "r2": 0.9}, "2": {"mse": 0.40, "r2": 0.9}}
                ),
                job(3, "failed"),
            ],
        )

    def test_metrics_are_discovered_not_declared(self):
        self.assertEqual(self.result.metrics, ["mse", "r2"])

    def test_matrix_skips_failed_jobs(self):
        self.assertEqual(
            self.result.matrix("mse"),
            {"1": {"1": 0.10, "2": 0.20}, "2": {"1": 0.30, "2": 0.40}},
        )

    def test_stability_is_measured_across_jobs_not_pooled(self):
        scores = self.result.scores("mse")
        self.assertEqual(sorted(scores), ["1", "2"])
        self.assertAlmostEqual(scores["1"], 0.15)
        self.assertAlmostEqual(scores["2"], 0.35)
        self.assertAlmostEqual(
            self.result.stability()["mse"]["std"], stdev([0.15, 0.35])
        )

    def test_pooling_every_value_would_understate_the_spread(self):
        pooled = stdev([0.10, 0.20, 0.30, 0.40])
        self.assertLess(pooled, stdev([0.15, 0.35]))

    def test_one_job_has_no_std(self):
        single = ExperimentResult("x", [job(1, **{"1": {"mse": 0.5}})])
        self.assertEqual(
            single.stability()["mse"], {"mean": 0.5, "std": None, "stable": None}
        )

    def test_infer_seeds_are_discovered(self):
        self.assertEqual(self.result.infer_seeds, ["1", "2"])

    def test_chosen_infer_seeds_replace_the_mean_over_all_of_them(self):
        self.assertEqual(
            self.result.scores("mse", infer_seeds=["1"]), {"1": 0.10, "2": 0.30}
        )
        self.assertAlmostEqual(
            self.result.stability(["2"])["mse"]["std"], stdev([0.20, 0.40])
        )

    def test_infer_stability_is_per_checkpoint(self):
        stability = self.result.infer_stability("mse")
        self.assertEqual(sorted(stability), ["1", "2"])
        self.assertAlmostEqual(stability["1"]["std"], stdev([0.10, 0.20]))
        self.assertAlmostEqual(stability["1"]["spread"], 0.10)

    def test_infer_stability_with_one_infer_seed_has_no_std(self):
        single = ExperimentResult("x", [job(1, **{"1": {"mse": 0.5}})])
        self.assertEqual(
            single.infer_stability("mse")["1"],
            {"mean": 0.5, "std": None, "stable": None},
        )

    def test_same_checkpoint_hash_is_reported_as_a_duplicate(self):
        result = ExperimentResult(
            "x",
            [
                {
                    **job(1, **{"1": {"mse": 0.1}}),
                    "checkpoint": "a",
                    "checkpoint_hash": "h1",
                },
                {
                    **job(2, **{"1": {"mse": 0.1}}),
                    "checkpoint": "b",
                    "checkpoint_hash": "h1",
                },
                {
                    **job(3, **{"1": {"mse": 0.2}}),
                    "checkpoint": "c",
                    "checkpoint_hash": "h2",
                },
            ],
        )
        self.assertEqual(result.duplicate_checkpoints(), [["a", "b"]])
        self.assertEqual(self.result.duplicate_checkpoints(), [])

    def test_a_null_score_is_skipped_not_averaged(self):
        result = ExperimentResult(
            "x",
            [
                job(1, **{"1": {"mse": 0.1}, "2": {"mse": None}}),
                job(2, **{"1": {"mse": None}, "2": {"mse": None}}),
            ],
        )
        self.assertEqual(result.scores("mse"), {"1": 0.1})

    def test_independent_scores_count_a_repeated_checkpoint_once(self):
        a = job(1, **{"0": {"mse": 0.1}})
        b = job(2, **{"0": {"mse": 0.1}})
        c = job(3, **{"0": {"mse": 0.3}})
        a["checkpoint_hash"] = b["checkpoint_hash"] = "same"
        c["checkpoint_hash"] = "other"
        result = ExperimentResult("x", [a, b, c])
        self.assertEqual(len(result.scores("mse")), 3)
        self.assertEqual(len(result.independent_scores("mse")), 2)

    def test_a_repeated_checkpoint_without_a_score_does_not_hide_its_twin(self):
        a = job(1, **{"0": {"mse": None}})
        b = job(2, **{"0": {"mse": 0.4}})
        a["checkpoint_hash"] = b["checkpoint_hash"] = "same"
        result = ExperimentResult("x", [a, b])
        self.assertEqual(result.independent_scores("mse"), {"2": 0.4})

    def test_progress_label_is_a_ceiling_while_running_and_notes_early_stops(self):
        def make(status, done, failed=0, total=5):
            jobs = [job(i, **{"0": {"mse": 0.1}}) for i in range(done)]
            jobs += [{"train_seed": 90 + i, "status": "failed"} for i in range(failed)]
            return ExperimentResult("x", jobs, total, status)

        self.assertEqual(make("running", 0).progress_label(), "0 done, up to 5 left")
        self.assertEqual(make("running", 2).progress_label(), "2 done, up to 3 left")
        self.assertEqual(
            make("running", 2, failed=1).progress_label(), "2 done, up to 2 left"
        )
        self.assertEqual(make("running", 5).progress_label(), "5 of 5 jobs done")
        self.assertEqual(
            make("completed", 3).progress_label(), "3 jobs done, stopped early"
        )
        self.assertEqual(make("completed", 5).progress_label(), "5 of 5 jobs done")
        # Missing jobs that failed are not an early stop
        self.assertEqual(
            make("completed", 3, failed=2).progress_label(), "3 of 5 jobs done"
        )
        self.assertEqual(make("cancelled", 2).progress_label(), "2 of 5 jobs done")

    def test_round_trips_through_the_envelope(self):
        payload = self.result.as_dict()
        self.assertEqual(
            sorted(payload),
            ["id", "jobs", "matrix", "metrics", "progress", "stability", "status"],
        )
        again = ExperimentResult.from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(again.as_dict(), payload)


class FromDetailTests(unittest.TestCase):
    """The API wraps each runner record in ``result``; the envelope unwraps it."""

    def detail(self, **extra):
        return {
            "experiment_id": "exp-1",
            "status": "running",
            "jobs": [
                {
                    "train_seed": 1,
                    "status": "completed",
                    "result": job(1, **{"1": {"mse": 0.1}}),
                },
                {
                    "train_seed": None,
                    "status": "completed",
                    "result": {
                        "checkpoint": "seed1_915283",
                        "status": "completed",
                        "metrics": {"8": {"mse": 0.2}},
                    },
                },
            ],
            **extra,
        }

    def test_unwraps_db_rows(self):
        result = ExperimentResult.from_detail(self.detail())
        self.assertEqual(result.id, "exp-1")
        self.assertEqual(sorted(result.scores("mse")), ["1", "seed1_915283"])

    def test_database_status_wins_over_the_derived_one(self):
        result = ExperimentResult.from_detail(self.detail())
        self.assertEqual(result.status, "running")
        self.assertEqual(ExperimentResult("x", result.jobs).status, "completed")

    def test_evaluate_jobs_do_not_collapse_into_one_row(self):
        jobs = [
            {
                "train_seed": None,
                "status": "completed",
                "result": {
                    "checkpoint": name,
                    "status": "completed",
                    "metrics": {"8": {"mse": value}},
                },
            }
            for name, value in (("ckpt_a", 0.1), ("ckpt_b", 0.2), ("ckpt_c", 0.3))
        ]
        result = ExperimentResult.from_detail({"experiment_id": "e", "jobs": jobs})
        self.assertEqual(len(result.matrix("mse")), 3)
        self.assertIsNotNone(result.stability()["mse"]["std"])


if __name__ == "__main__":
    unittest.main()
