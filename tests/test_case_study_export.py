"""PDF export for the Results case-study view."""

from __future__ import annotations

import unittest

import pandas as pd
from pypdf import PdfReader

from dashboard import graphs, pdf_export
from src.results import ExperimentResult


def job(unit, **metrics):
    return {
        "train_seed": unit,
        "split_seed": 0,
        "status": "completed",
        "metrics": {str(seed): values for seed, values in metrics.items()},
    }


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(__import__("io").BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


class CaseStudyExportTests(unittest.TestCase):
    def test_pdf_contains_full_results_payload(self):
        result = ExperimentResult(
            "exp-abcd-1234",
            [
                job(1, **{"1": {"mse": 0.10, "r2": 0.90}}),
                job(2, **{"1": {"mse": 0.30, "r2": 0.80}}),
            ],
        )
        metrics = ["mse", "r2"]
        seed_ids = ["1", "2"]
        leads = {"mse": 0.05}
        baselines = {"mse": {"1": 0.05, "2": 0.20}}
        baseline_id = "baseline-run-48ad8519"
        table = graphs.seed_scores_table(result, metrics, leads)
        lead_figure = graphs.lead_vs_spread_chart(result, metrics, leads, baselines)
        mean_d_figure = graphs.mean_of_d_chart(result, metrics, baselines)
        compared = graphs.comparison_table(result, metrics, leads, baselines)
        self.assertIsNotNone(mean_d_figure)
        matrix = pd.DataFrame.from_dict(result.matrix("mse"), orient="index")
        pdf = pdf_export.build_pdf(
            result.id,
            "completed",
            matrix,
            "mse",
            result.stability()["mse"],
            table,
            lead_figure,
            adapter="dummy",
            backbone="linear",
            metrics=metrics,
            seed_ids=seed_ids,
            baselines=baselines,
            baseline_experiment_id=baseline_id,
            comparison_table=compared,
            mean_d_figure=mean_d_figure,
            leads=leads,
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 2000)
        text = _pdf_text(pdf)
        self.assertIn("exp-abcd-1234", text)
        self.assertIn("dummy", text)
        self.assertIn("linear", text)
        self.assertIn("Seed matrix", text)
        self.assertIn("Stability", text)
        self.assertIn("Baseline per train seed", text)
        self.assertIn(baseline_id, text)
        self.assertIn("Seed scores", text)
        self.assertIn("Lead vs seed spread", text)
        self.assertIn("Mean of d with 95% CI", text)
        self.assertIn("Baseline comparison", text)
        reader = PdfReader(__import__("io").BytesIO(pdf))
        # Portrait A4: width < height, three logical sections across pages.
        self.assertGreaterEqual(len(reader.pages), 2)
        page = reader.pages[0]
        self.assertLess(float(page.mediabox.width), float(page.mediabox.height))

    def test_pdf_uses_typed_baselines_when_no_picker(self):
        result = ExperimentResult(
            "exp-typed-9999",
            [
                job(1, **{"1": {"mse": 0.10}}),
                job(2, **{"1": {"mse": 0.30}}),
            ],
        )
        baselines = {"mse": {"1": 0.01, "2": 0.02}}
        table = graphs.seed_scores_table(result, ["mse"], {})
        lead_figure = graphs.lead_vs_spread_chart(result, ["mse"], {}, baselines)
        mean_d_figure = graphs.mean_of_d_chart(result, ["mse"], baselines)
        matrix = pd.DataFrame.from_dict(result.matrix("mse"), orient="index")
        pdf = pdf_export.build_pdf(
            result.id,
            "completed",
            matrix,
            "mse",
            result.stability()["mse"],
            table,
            lead_figure,
            metrics=["mse"],
            seed_ids=["1", "2"],
            baselines=baselines,
            baseline_experiment_id=None,
            mean_d_figure=mean_d_figure,
        )
        text = _pdf_text(pdf)
        self.assertIn("typed by hand", text)
        self.assertIn("0.01", text)
        self.assertIn("0.02", text)

    def test_lead_chart_pdf_without_baselines(self):
        result = ExperimentResult(
            "exp-abcd-1234",
            [
                job(1, **{"1": {"mse": 0.10}}),
                job(2, **{"1": {"mse": 0.30}}),
            ],
        )
        table = graphs.seed_scores_table(result, ["mse"], {"mse": 0.05})
        figure = graphs.lead_vs_spread_chart(result, ["mse"], {"mse": 0.05})
        matrix = pd.DataFrame.from_dict(result.matrix("mse"), orient="index")
        pdf = pdf_export.build_pdf(
            result.id,
            "completed",
            matrix,
            "mse",
            result.stability()["mse"],
            table,
            figure,
            metrics=["mse"],
            seed_ids=["1", "2"],
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        text = _pdf_text(pdf)
        self.assertIn("No mean-of-d chart", text)


if __name__ == "__main__":
    unittest.main()
