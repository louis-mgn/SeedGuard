"""PDF export for the Results case-study view."""

from __future__ import annotations

import unittest

import pandas as pd

from dashboard.export import build_case_study_pdf
from src.results import ExperimentResult
from src.stats.dashboard import case_table, lead_vs_spread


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
        table = case_table(result, leads={"mse": 0.05})
        chart = lead_vs_spread(result, leads={"mse": 0.05})
        matrix = pd.DataFrame.from_dict(result.matrix("mse"), orient="index")
        pdf = build_case_study_pdf(
            experiment_id=result.id,
            status="completed",
            case_table=table,
            lead_vs_spread=chart,
            seed_matrix=matrix,
            stability=result.stability()["mse"],
            metric="mse",
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 2000)


if __name__ == "__main__":
    unittest.main()
