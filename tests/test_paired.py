"""R = lead / std, and mean / sample std / 95% CI of paired differences."""

from __future__ import annotations

import unittest
from math import sqrt
from statistics import mean, stdev

from src.stats.paired import (
    complete_baseline,
    effect_ratio,
    metric_comparison,
    paired_summary,
    t_critical,
)
from src.stats.stability import summarize


class TCriticalTests(unittest.TestCase):
    def test_two_seed_interval_uses_df_one(self):
        self.assertAlmostEqual(t_critical(1), 12.7062047362)

    def test_large_df_uses_the_normal_quantile(self):
        self.assertAlmostEqual(t_critical(31), 1.9599639845)
        self.assertAlmostEqual(t_critical(100), 1.9599639845)

    def test_needs_a_positive_df(self):
        with self.assertRaises(ValueError):
            _ = t_critical(0)


class EffectRatioTests(unittest.TestCase):
    def test_lead_over_std(self):
        self.assertAlmostEqual(effect_ratio(0.2, 0.1), 2.0)

    def test_zero_std_has_no_ratio(self):
        self.assertIsNone(effect_ratio(0.05, 0.0))

    def test_missing_lead_has_no_ratio(self):
        self.assertIsNone(effect_ratio(None, 0.1))


class PairedDifferenceTests(unittest.TestCase):
    def test_mean_std_and_confidence_interval(self):
        # new 0.40, 0.48 against baselines 0.30, 0.36 → d = 0.10, 0.12
        scores = {"1": 0.40, "2": 0.48}
        baselines = {"1": 0.30, "2": 0.36}
        summary = paired_summary(scores, baselines)
        differences = [0.10, 0.12]
        average = mean(differences)
        spread = stdev(differences)
        half = t_critical(1) * spread / sqrt(2)
        self.assertEqual(summary["seeds"], ["1", "2"])
        for got, expected in zip(summary["d"], differences, strict=True):
            self.assertAlmostEqual(got, expected)
        self.assertAlmostEqual(summary["mean"], average)
        self.assertAlmostEqual(summary["std"], spread)
        self.assertAlmostEqual(summary["ci_low"], average - half)
        self.assertAlmostEqual(summary["ci_high"], average + half)
        self.assertEqual(summary["confidence"], 0.95)
        self.assertEqual(summary["n"], 2)

    def test_seed_order_follows_the_case_table(self):
        # "2" sorts before "10" because the id is shorter, same as the table.
        summary = paired_summary({"10": 0.5, "2": 0.3}, {"10": 0.1, "2": 0.1})
        self.assertEqual(summary["seeds"], ["2", "10"])
        self.assertAlmostEqual(summary["d"][0], 0.2)
        self.assertAlmostEqual(summary["d"][1], 0.4)

    def test_a_missing_seed_is_not_filled_in(self):
        self.assertIsNone(paired_summary({"1": 0.4, "2": 0.5}, {"1": 0.1}))
        self.assertIsNone(complete_baseline({"1": 0.4, "2": 0.5}, {"1": 0.1}))

    def test_one_seed_cannot_estimate_a_sample_std(self):
        self.assertIsNone(paired_summary({"1": 0.4}, {"1": 0.1}))

    def test_equal_baselines_are_kept_when_each_seed_was_entered(self):
        # The user typed 0.2 twice. That is not the same as copying one cell.
        summary = paired_summary({"1": 0.4, "2": 0.6}, {"1": 0.2, "2": 0.2})
        self.assertAlmostEqual(summary["d"][0], 0.2)
        self.assertAlmostEqual(summary["d"][1], 0.4)

    def test_std_of_d_matches_sample_stdev(self):
        summary = paired_summary(
            {"1": 0.1, "2": 0.2, "3": 0.3}, {"1": 0, "2": 0, "3": 0}
        )
        self.assertAlmostEqual(summary["std"], stdev([0.1, 0.2, 0.3]))
        self.assertAlmostEqual(summary["std"], summarize([0.1, 0.2, 0.3])["std"])


class MetricComparisonTests(unittest.TestCase):
    def setUp(self):
        self.scores = {"1": 0.40, "2": 0.48}

    def test_typed_lead_is_not_a_per_seed_baseline(self):
        row = metric_comparison("Recall@50", "R@50", self.scores, 0.014, None)
        self.assertIsNone(row["paired"])
        self.assertEqual(row["lead_source"], "typed_lead")
        self.assertAlmostEqual(row["lead"], 0.014)
        self.assertAlmostEqual(row["std"], summarize([0.40, 0.48])["std"])
        self.assertAlmostEqual(row["r"], 0.014 / row["std"])

    def test_mean_of_d_replaces_the_typed_lead_in_r(self):
        row = metric_comparison(
            "Recall@50",
            "R@50",
            self.scores,
            0.014,
            {"1": 0.30, "2": 0.36},
        )
        self.assertEqual(row["lead_source"], "mean_d")
        self.assertAlmostEqual(row["lead"], 0.11)
        self.assertAlmostEqual(row["r"], 0.11 / summarize([0.40, 0.48])["std"])
        self.assertNotAlmostEqual(row["r"], 0.014 / row["std"])

    def test_partial_baseline_falls_back_to_the_typed_lead(self):
        row = metric_comparison(
            "mse",
            "mse",
            self.scores,
            0.05,
            {"1": 0.10},
        )
        self.assertIsNone(row["paired"])
        self.assertEqual(row["lead_source"], "typed_lead")
        self.assertAlmostEqual(row["r"], 0.05 / row["std"])

    def test_no_lead_and_no_baseline_has_no_ratio(self):
        row = metric_comparison("mse", "mse", self.scores, None, None)
        self.assertIsNone(row["r"])
        self.assertIsNone(row["lead_source"])

    def test_identical_seed_scores_have_no_ratio(self):
        row = metric_comparison("mse", "mse", {"1": 0.5, "2": 0.5}, 0.1, None)
        self.assertEqual(row["std"], 0.0)
        self.assertIsNone(row["r"])


if __name__ == "__main__":
    unittest.main()
