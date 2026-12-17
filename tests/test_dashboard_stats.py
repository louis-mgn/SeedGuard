"""Unit tests for dashboard-ready stats payloads and matplotlib helpers."""

from __future__ import annotations

import unittest

from src.results import ExperimentResult
from src.stats.dashboard import (
    case_table,
    dashboard_stats,
    lead_vs_spread,
    short_metric_label,
)


def job(unit, status="completed", **metrics):
    record = {"train_seed": unit, "split_seed": 0, "status": status}
    if status == "completed":
        record["metrics"] = {str(seed): values for seed, values in metrics.items()}
    else:
        record["error"] = "boom"
    return record


class ShortLabelTests(unittest.TestCase):
    def test_common_recsys_abbreviations(self):
        self.assertEqual(short_metric_label("Recall@50"), "R@50")
        self.assertEqual(short_metric_label("Recall_True@10"), "RT@10")
        self.assertEqual(short_metric_label("NDCG@10"), "N@10")
        self.assertEqual(short_metric_label("MRR@10"), "M@10")
        self.assertEqual(short_metric_label("AUC"), "AUC")


class CaseTableTests(unittest.TestCase):
    def setUp(self):
        self.result = ExperimentResult(
            "exp-1",
            [
                job(1, **{"1": {"mse": 0.10, "r2": 0.90}}),
                job(2, **{"1": {"mse": 0.30, "r2": 0.80}}),
            ],
        )

    def test_rows_include_mean_and_spread(self):
        payload = case_table(self.result)
        self.assertEqual(payload["experiment_id"], "exp-1")
        self.assertEqual(payload["n_seeds"], 2)
        by_metric = {row["metric"]: row for row in payload["rows"]}
        self.assertAlmostEqual(by_metric["mse"]["mean"], 0.20)
        self.assertAlmostEqual(by_metric["mse"]["spread"], 0.20)
        self.assertEqual(by_metric["mse"]["seed:1"], 0.10)
        self.assertEqual(by_metric["mse"]["seed:2"], 0.30)
        self.assertEqual(by_metric["mse"]["best_keys"], ["seed:2"])
        self.assertEqual(by_metric["mse"]["worst_keys"], ["seed:1"])

    def test_optional_leads_become_a_column(self):
        payload = case_table(self.result, leads={"mse": 0.05})
        keys = [column["key"] for column in payload["columns"]]
        self.assertIn("lead", keys)
        by_metric = {row["metric"]: row for row in payload["rows"]}
        self.assertEqual(by_metric["mse"]["lead"], 0.05)
        self.assertIsNone(by_metric["r2"]["lead"])

    def test_metric_filter(self):
        payload = case_table(self.result, metrics=["mse"])
        self.assertEqual([row["metric"] for row in payload["rows"]], ["mse"])


class LeadVsSpreadTests(unittest.TestCase):
    def setUp(self):
        self.result = ExperimentResult(
            "exp-1",
            [
                job(1, **{"1": {"Recall@50": 0.40}}),
                job(2, **{"1": {"Recall@50": 0.48}}),
            ],
        )

    def test_without_leads_uses_mean_series(self):
        payload = lead_vs_spread(self.result)
        self.assertEqual(payload["labels"], ["R@50"])
        self.assertEqual(payload["series"][0]["key"], "mean")
        self.assertAlmostEqual(payload["series"][0]["values"][0], 0.44)
        self.assertAlmostEqual(payload["series"][1]["values"][0], 0.08)

    def test_with_leads_uses_lead_series(self):
        payload = lead_vs_spread(self.result, leads={"Recall@50": 0.014})
        self.assertEqual(payload["series"][0]["key"], "lead")
        self.assertEqual(payload["series"][0]["values"], [0.014])
        self.assertAlmostEqual(payload["series"][1]["values"][0], 0.08)
        self.assertIn("seed noise", payload["title"].lower())
        self.assertIn("ecr", payload["series"][0]["label"].lower())
        comparison = payload["comparisons"][0]
        self.assertEqual(comparison["lead_source"], "typed_lead")
        self.assertIsNone(comparison["paired"])
        self.assertAlmostEqual(comparison["r"], 0.014 / comparison["std"])

    def test_per_seed_baselines_do_not_replace_the_bars(self):
        payload = lead_vs_spread(
            self.result,
            leads={"Recall@50": 0.014},
            baselines={"Recall@50": {"1": 0.30, "2": 0.36}},
        )
        # The teal bar stays the typed claim. R uses the mean of d instead.
        self.assertEqual(payload["series"][0]["values"], [0.014])
        comparison = payload["comparisons"][0]
        self.assertEqual(comparison["lead_source"], "mean_d")
        self.assertAlmostEqual(comparison["lead"], 0.11)
        self.assertAlmostEqual(comparison["paired"]["d"][0], 0.10)
        self.assertAlmostEqual(comparison["paired"]["d"][1], 0.12)
        self.assertIn("d_i", payload["paired_caption"])

    def test_typed_lead_is_not_copied_onto_seeds(self):
        payload = lead_vs_spread(self.result, leads={"Recall@50": 0.014})
        self.assertIsNone(payload["comparisons"][0]["paired"])


class BundleAndGraphTests(unittest.TestCase):
    def test_dashboard_stats_bundle(self):
        result = ExperimentResult(
            "exp-1",
            [job(1, **{"1": {"mse": 0.1}}), job(2, **{"1": {"mse": 0.2}})],
        )
        bundle = dashboard_stats(result, leads={"mse": 0.05})
        self.assertEqual(
            sorted(bundle),
            ["case_table", "experiment_id", "lead_vs_spread", "stability"],
        )
        self.assertEqual(bundle["case_table"]["rows"][0]["lead"], 0.05)

    def test_lead_chart_annotates_r(self):
        from dashboard.graphs import lead_vs_spread_chart, seed_scores_table

        result = ExperimentResult(
            "exp-1",
            [job(1, **{"1": {"mse": 0.1}}), job(2, **{"1": {"mse": 0.3}})],
        )
        frame = seed_scores_table(result, ["mse"], {"mse": 0.05})
        self.assertEqual(
            list(frame.columns),
            ["METRIC", "SEED 1", "SEED 2", "MEAN", "SPREAD", "LEAD OVER BASELINE"],
        )
        figure = lead_vs_spread_chart(result, ["mse"], {"mse": 0.05})
        self.assertEqual(len(figure.axes), 1)
        ratio_labels = [text.get_text() for text in figure.axes[0].texts]
        self.assertTrue(any(label.startswith("R =") for label in ratio_labels))

    def test_mean_of_d_chart_draws_zero_line_and_interval(self):
        from dashboard.graphs import mean_of_d_chart

        result = ExperimentResult(
            "exp-1",
            [
                job(1, **{"1": {"auc": 0.90}}),
                job(2, **{"1": {"auc": 0.92}}),
            ],
        )
        baselines = {"auc": {"1": 0.80, "2": 0.81}}
        figure = mean_of_d_chart(result, ["auc"], baselines)
        self.assertIsNotNone(figure)
        axes = figure.axes[0]
        # One vertical zero line.
        self.assertTrue(any(line.get_xdata()[0] == 0 for line in axes.get_lines()))
        self.assertIn("Mean of d", axes.get_title(loc="left"))
        self.assertIsNone(mean_of_d_chart(result, ["auc"], None))


if __name__ == "__main__":
    unittest.main()
