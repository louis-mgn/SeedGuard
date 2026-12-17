"""Unit tests for Results chart helpers still used by the dashboard."""

from __future__ import annotations

import unittest

from src.results import ExperimentResult
from src.stats.dashboard import short_metric_label
from src.stats.paired import metric_comparison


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


class ComparisonForChartsTests(unittest.TestCase):
    def setUp(self):
        self.result = ExperimentResult(
            "exp-1",
            [
                job(1, **{"1": {"Recall@50": 0.40}}),
                job(2, **{"1": {"Recall@50": 0.48}}),
            ],
        )

    def test_typed_lead_drives_r_without_baselines(self):
        scores = self.result.scores("Recall@50")
        comparison = metric_comparison(
            "Recall@50", "R@50", scores, 0.014, None
        )
        self.assertEqual(comparison["lead_source"], "typed_lead")
        self.assertIsNone(comparison["paired"])
        self.assertAlmostEqual(comparison["r"], 0.014 / comparison["std"])

    def test_per_seed_baselines_set_mean_of_d_for_r(self):
        scores = self.result.scores("Recall@50")
        comparison = metric_comparison(
            "Recall@50",
            "R@50",
            scores,
            0.014,
            {"1": 0.30, "2": 0.36},
        )
        self.assertEqual(comparison["lead_source"], "mean_d")
        self.assertAlmostEqual(comparison["lead"], 0.11)
        self.assertAlmostEqual(comparison["paired"]["d"][0], 0.10)
        self.assertAlmostEqual(comparison["paired"]["d"][1], 0.12)

    def test_typed_lead_is_not_copied_onto_seeds(self):
        scores = self.result.scores("Recall@50")
        comparison = metric_comparison(
            "Recall@50", "R@50", scores, 0.014, None
        )
        self.assertIsNone(comparison["paired"])


class GraphTests(unittest.TestCase):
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
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        from dashboard.graphs import _fmt, mean_of_d_chart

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
        self.assertTrue(any(line.get_xdata()[0] == 0 for line in axes.get_lines()))
        self.assertIn("Mean of d", axes.get_title(loc="left"))
        legend = axes.get_legend()
        self.assertIsNotNone(legend)
        # Annotations keep a closing bracket and stay inside the axes (not clipped).
        labels = [text.get_text() for text in axes.texts]
        self.assertTrue(any(label.endswith("]") for label in labels))
        self.assertTrue(all("e-" not in label.lower() for label in labels))
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        title_box = axes.title.get_window_extent(renderer)
        legend_box = legend.get_window_extent(renderer)
        self.assertFalse(title_box.overlaps(legend_box))
        axes_box = axes.get_window_extent(renderer)
        for text in axes.texts:
            if not text.get_text().endswith("]"):
                continue
            box = text.get_window_extent(renderer)
            self.assertLessEqual(box.x1, axes_box.x1 + 1.0)
        self.assertEqual(_fmt(-3.649e-05), "-0.00003649")
        self.assertIsNone(mean_of_d_chart(result, ["auc"], None))

    def test_mean_of_d_chart_needs_at_least_two_seeds(self):
        from dashboard.graphs import mean_of_d_chart

        result = ExperimentResult(
            "exp-1",
            [job(0, **{"1": {"accuracy": 0.87}})],
        )
        # A complete one-seed baseline is still not enough for a CI of the mean.
        self.assertIsNone(
            mean_of_d_chart(result, ["accuracy"], {"accuracy": {"0": 0.80}})
        )


if __name__ == "__main__":
    unittest.main()
