from seedguard.metrics.evaluator import Evaluator


class MRREvaluator(Evaluator):
	def compute(self, recommended_items, relevant_items, k=None):
		"""Return the reciprocal rank of the first relevant item, optionally at k."""
		relevant_items = set(relevant_items)
		ranked_items = list(dict.fromkeys(recommended_items))
		if k is not None:
			ranked_items = ranked_items[:k]

		for rank, item in enumerate(ranked_items, start=1):
			if item in relevant_items:
				return 1 / rank

		return 0.0


def compute_mrr(recommended_items, relevant_items, k=None):
	return MRREvaluator().compute(recommended_items, relevant_items, k)