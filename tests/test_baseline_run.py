"""Aligning a baseline experiment onto the current run's seed grid."""

from __future__ import annotations

import unittest

from src.results import ExperimentResult
from src.stats.baseline_run import align_baseline_scores, baseline_option_label
from src.stats.paired import complete_baseline
from dashboard.graphs import mean_of_d_chart


def job(unit, status="completed", **metrics):
    record = {"train_seed": unit, "split_seed": 0, "status": status}
    if status == "completed":
        record["metrics"] = {str(seed): values for seed, values in metrics.items()}
    else:
        record["error"] = "boom"
    return record


class AlignBaselineScoresTests(unittest.TestCase):
    def test_copies_matching_seeds_and_leaves_gaps(self):
        current = ExperimentResult(
            "new",
            [
                job(1, **{"1": {"mse": 0.20, "r2": 0.90}}),
                job(2, **{"1": {"mse": 0.30, "r2": 0.80}}),
                job(3, **{"1": {"mse": 0.25, "r2": 0.85}}),
            ],
        )
        baseline = ExperimentResult(
            "old",
            [
                job(1, **{"1": {"mse": 0.10, "r2": 0.70}}),
                job(2, **{"1": {"mse": 0.15}}),  # r2 missing on seed 2
                # seed 3 absent entirely
            ],
        )
        cells, notes = align_baseline_scores(current, baseline, ["mse", "r2"])
        self.assertEqual(cells["mse"], {"1": 0.10, "2": 0.15})
        self.assertEqual(cells["r2"], {"1": 0.70})
        self.assertTrue(any("mse" in note and "3" in note for note in notes))
        self.assertTrue(any("r2" in note and "2" in note for note in notes))
        self.assertTrue(any("r2" in note and "3" in note for note in notes))
        # Partial mse row must not become a paired baseline.
        self.assertIsNone(complete_baseline(current.scores("mse"), cells["mse"]))

    def test_complete_overlap_feeds_mean_of_d_chart(self):
        current = ExperimentResult(
            "new",
            [
                job(1, **{"1": {"mse": 0.20}}),
                job(2, **{"1": {"mse": 0.30}}),
                job(3, **{"1": {"mse": 0.25}}),
            ],
        )
        baseline = ExperimentResult(
            "old",
            [
                job(1, **{"1": {"mse": 0.10}}),
                job(2, **{"1": {"mse": 0.12}}),
                job(3, **{"1": {"mse": 0.11}}),
            ],
        )
        cells, notes = align_baseline_scores(current, baseline, ["mse"])
        self.assertEqual(notes, [])
        ready = {
            metric: complete_baseline(current.scores(metric), row)
            for metric, row in cells.items()
        }
        self.assertIsNotNone(ready["mse"])
        figure = mean_of_d_chart(current, ["mse"], ready)
        self.assertIsNotNone(figure)

    def test_missing_metric_is_reported(self):
        current = ExperimentResult(
            "new",
            [job(1, **{"1": {"accuracy": 0.9}}), job(2, **{"1": {"accuracy": 0.8}})],
        )
        baseline = ExperimentResult(
            "old",
            [job(1, **{"1": {"mse": 0.1}}), job(2, **{"1": {"mse": 0.2}})],
        )
        cells, notes = align_baseline_scores(current, baseline, ["accuracy"])
        self.assertEqual(cells["accuracy"], {})
        self.assertTrue(any("accuracy" in note for note in notes))

    def test_option_label_includes_short_id(self):
        label = baseline_option_label(
            {
                "created_at": "2026-12-16T14:35:08+00:00",
                "adapter": "dummy",
                "backbone": "linear",
                "experiment_id": "5a726ed2-22ed-4d91-bec5-d4a169e182fd",
            }
        )
        self.assertIn("dummy/linear", label)
        self.assertIn("5a726ed2", label)


if __name__ == "__main__":
    unittest.main()
