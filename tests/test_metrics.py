import unittest

from src.metrics.auc import compute_auc
from src.metrics.evaluator import Evaluator
from src.metrics.mrr import compute_mrr
from src.metrics.ndcg import compute_ndcg
from src.metrics.recall import compute_recall


class MetricTests(unittest.TestCase):
    def test_evaluator_is_abstract(self):
        with self.assertRaises(TypeError):
            _ = Evaluator()  # type: ignore

    def test_recall_at_k(self):
        self.assertEqual(compute_recall(["a", "b", "c"], ["b", "c"], k=2), 0.5)

    def test_ndcg_perfect_ranking(self):
        self.assertEqual(compute_ndcg(["a", "b"], ["a", "b"]), 1.0)

    def test_mrr_uses_first_relevant_rank(self):
        self.assertEqual(compute_mrr(["a", "b", "c"], ["c"]), 1 / 3)

    def test_auc_counts_ties_as_half(self):
        self.assertEqual(
            compute_auc({"liked": 0.5, "disliked": 0.5}, ["liked"], ["disliked"]), 0.5
        )

    def test_auc_rejects_overlapping_classes(self):
        with self.assertRaises(ValueError):
            _ = compute_auc({"movie": 1.0}, ["movie"], ["movie"])


if __name__ == "__main__":
    _ = unittest.main()
