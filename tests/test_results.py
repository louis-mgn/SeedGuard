import json
import tempfile
import unittest
from pathlib import Path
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

    def test_round_trips_through_the_envelope(self):
        payload = self.result.as_dict()
        self.assertEqual(
            sorted(payload),
            ["id", "jobs", "matrix", "metrics", "progress", "stability", "status"],
        )
        again = ExperimentResult.from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(again.as_dict(), payload)


class LoadTests(unittest.TestCase):
    def test_from_dir_reads_seed_files(self):
        tmp = Path(tempfile.mkdtemp()) / "run1"
        tmp.mkdir()
        (tmp / "seed1.json").write_text(json.dumps(job(1, **{"1": {"mse": 0.1}})))
        (tmp / "seedabc.npy.json").write_text(
            json.dumps(
                {
                    "checkpoint": "abc.npy",
                    "status": "completed",
                    "metrics": {"1": {"mse": 0.2}},
                }
            )
        )
        result = ExperimentResult.from_dir(tmp)
        self.assertEqual(result.id, "run1")
        self.assertEqual(sorted(result.scores("mse")), ["1", "abc.npy"])


if __name__ == "__main__":
    unittest.main()
