from __future__ import annotations

from typing import Any

from src.metrics.evaluator import Evaluator


class MRREvaluator(Evaluator):
    def compute(
        self,
        recommended_items: list[Any],
        relevant_items: list[Any],
        k: int | None = None,
    ):
        """Return the reciprocal rank of the first relevant item, optionally at k."""
        relevant_items = list(set(relevant_items))
        ranked_items = list(dict.fromkeys(recommended_items))
        if k is not None:
            ranked_items = ranked_items[:k]

        for rank, item in enumerate(ranked_items, start=1):
            if item in relevant_items:
                return 1 / rank

        return 0.0


def compute_mrr(
    recommended_items: list[Any], relevant_items: list[Any], k: int | None = None
):
    return MRREvaluator().compute(recommended_items, relevant_items, k)
