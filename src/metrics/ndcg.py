from __future__ import annotations

from math import log2
from typing import Any

from src.metrics.evaluator import Evaluator


class NDCGEvaluator(Evaluator):
    def compute(
        self,
        recommended_items: list[Any],
        relevant_items: list[Any],
        k: int | None = None,
    ):
        """Return NDCG for a ranked list with binary relevance labels."""
        relevant_items = list(set(relevant_items))
        ranked_items = list(dict.fromkeys(recommended_items))
        if k is not None:
            ranked_items = ranked_items[:k]

        if not relevant_items or not ranked_items:
            return 0.0

        dcg = sum(
            1 / log2(rank + 2)
            for rank, item in enumerate(ranked_items)
            if item in relevant_items
        )
        ideal_dcg = sum(
            1 / log2(rank + 2)
            for rank in range(min(len(relevant_items), len(ranked_items)))
        )

        return dcg / ideal_dcg


def compute_ndcg(
    recommended_items: list[Any], relevant_items: list[Any], k: int | None = None
):
    return NDCGEvaluator().compute(recommended_items, relevant_items, k)
