"""PDF export for the Results case-study view."""

from __future__ import annotations

import unittest

import pandas as pd

from dashboard import graphs, pdf_export
from src.results import ExperimentResult


def job(unit, **metrics):
    return {
        "train_seed": unit,
        "split_seed": 0,
        "status": "completed",
        "metrics": {str(seed): values for seed, values in metrics.items()},
    }


class CaseStudyExportTests(unittest.TestCase):
    def test_pdf_contains_tables_and_chart(self):
        result = ExperimentResult(
            "exp-abcd-1234",
            [
                job(1, **{"1": {"mse": 0.10, "r2": 0.90}}),
                job(2, **{"1": {"mse": 0.30, "r2": 0.80}}),
            ],
        )
        metrics = ["mse", "r2"]
        leads = {"mse": 0.05}
        baselines = {"mse": {"1": 0.05, "2": 0.20}}
        table = graphs.seed_scores_table(result, metrics, leads)
        figure = graphs.mean_of_d_chart(result, metrics, baselines)
        self.assertIsNotNone(figure)
        matrix = pd.DataFrame.from_dict(result.matrix("mse"), orient="index")
        pdf = pdf_export.build_pdf(
            result.id,
            "completed",
            matrix,
            "mse",
            result.stability()["mse"],
            table,
            figure,
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 2000)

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
        )
        self.assertTrue(pdf.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
