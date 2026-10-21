from abc import ABC, abstractmethod


class Evaluator(ABC):
	"""Abstract base class for metric evaluators."""

	@abstractmethod
	def compute(self, *args, **kwargs):
		"""Compute a metric using the inputs required by its implementation."""
		raise NotImplementedError