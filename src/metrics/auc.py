from __future__ import annotations

from typing import Any

from src.metrics.evaluator import Evaluator


class AUCEvaluator(Evaluator):
    def compute(
        self,
        predicted_scores: dict[Any, float],
        liked_items: list[Any],
        disliked_items: list[Any],
    ):
        """Return pairwise AUC for liked and disliked items for one user."""
        liked_items = list(set(liked_items))
        disliked_items = list(set(disliked_items))
        if set(liked_items) & set(disliked_items):
            raise ValueError("An item cannot be both liked and disliked.")

        if not liked_items or not disliked_items:
            return 0.0

        liked_scores = [predicted_scores[item] for item in liked_items]
        disliked_scores = [predicted_scores[item] for item in disliked_items]
        pair_count = len(liked_scores) * len(disliked_scores)

        correct_pairs = 0.0
        for liked_score in liked_scores:
            for disliked_score in disliked_scores:
                if liked_score > disliked_score:
                    correct_pairs += 1
                elif liked_score == disliked_score:
                    correct_pairs += 0.5

        return correct_pairs / pair_count


def compute_auc(
    predicted_scores: dict[Any, float],
    liked_items: list[Any],
    disliked_items: list[Any],
):
    return AUCEvaluator().compute(predicted_scores, liked_items, disliked_items)
