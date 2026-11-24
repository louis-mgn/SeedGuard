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

    def test_plot_uses_payload_without_reshape(self):
        from dashboard.graphs import case_table_dataframe, plot_lead_vs_spread

        result = ExperimentResult(
            "exp-1",
            [job(1, **{"1": {"mse": 0.1}}), job(2, **{"1": {"mse": 0.3}})],
        )
        table = case_table(result)
        frame = case_table_dataframe(table)
        self.assertEqual(
            list(frame.columns), ["METRIC", "SEED 1", "SEED 2", "MEAN", "SPREAD"]
        )
        chart = lead_vs_spread(result, leads={"mse": 0.05})
        figure = plot_lead_vs_spread(chart)
        self.assertIsNotNone(figure)
        # Case-study paired bars: lead + spread on one axis.
        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(len(figure.axes[0].containers), 2)

        # Similar-scale mean/spread stay on one paired axis.
        similar = plot_lead_vs_spread(lead_vs_spread(result))
        self.assertEqual(len(similar.axes), 1)

        # Large mean vs tiny spread → dual panel so both stay readable.
        skewed = ExperimentResult(
            "exp-2",
            [job(1, **{"1": {"auc": 0.90}}), job(2, **{"1": {"auc": 0.91}})],
        )
        dual = plot_lead_vs_spread(lead_vs_spread(skewed))
        self.assertEqual(len(dual.axes), 2)
        self.assertAlmostEqual(dual.axes[0].containers[0].datavalues[0], 0.905)


if __name__ == "__main__":
    unittest.main()
