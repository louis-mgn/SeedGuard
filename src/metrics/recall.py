from __future__ import annotations

from typing import Any

from src.metrics.evaluator import Evaluator


class RecallEvaluator(Evaluator):
    def compute(
        self,
        recommended_items: list[Any],
        relevant_items: list[Any],
        k: int | None = None,
    ):
        """Return recall for the full recommendation list or its top-k items."""
        recommended_items = list(dict.fromkeys(recommended_items))
        if k is not None:
            recommended_items = recommended_items[:k]

        relevant_items = list(set(relevant_items))
        if not relevant_items:
            return 0.0

        return len(set(recommended_items) & set(relevant_items)) / len(relevant_items)


def compute_recall(
    recommended_items: list[Any], relevant_items: list[Any], k: int | None = None
):
    return RecallEvaluator().compute(recommended_items, relevant_items, k)
