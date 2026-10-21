"""Model-agnostic adapter contract for SeedGuard.

Adapters translate between SeedGuard and a model family. A developer integrates
a custom model by subclassing ``Adapter`` without changing SeedGuard's core.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainResult:
	"""Outcome of one training run.

	Attributes:
		checkpoint: JSON-serializable snapshot of the trained model state.
		checkpoint_hash: SHA-256 hex digest of the checkpoint payload.
		learning_curve: Per-epoch validation metrics for early-stopping callers.
	"""

	checkpoint: dict[str, Any]
	checkpoint_hash: str
	learning_curve: list[dict[str, float]] = field(default_factory=list)


class Adapter(ABC):
	"""Contract that every SeedGuard model adapter must implement.

	Class attributes describe capabilities for the control plane (manifest-style
	metadata). Instance methods perform training and evaluation.
	"""

	name: str
	valid_metrics: list[str]
	stochastic_sources: dict[str, list[str]]

	@abstractmethod
	def train(
		self,
		config: dict[str, Any],
		train_seed: int,
		split_seed: int,
	) -> TrainResult:
		"""Train a model under explicit training and split seeds.

		Args:
			config: Experiment configuration (dataset path, hyperparameters, …).
			train_seed: Controls training-time randomness (e.g. weight init).
			split_seed: Controls reproducible train/test data splitting.

		Returns:
			A ``TrainResult`` with the checkpoint, its hash, and a learning curve.
		"""
		raise NotImplementedError

	@abstractmethod
	def evaluate(
		self,
		checkpoint: dict[str, Any],
		infer_seed: int,
		metrics: list[str],
	) -> dict[str, float]:
		"""Evaluate a trained checkpoint under an explicit inference seed.

		Args:
			checkpoint: Checkpoint dict previously returned by ``train``.
			infer_seed: Controls inference-time randomness when the model uses it.
			metrics: Metric names requested by the caller (e.g. ``\"recall@5\"``).

		Returns:
			Mapping from metric name to a numeric value.

		Raises:
			ValueError: If a requested metric is not supported by this adapter.
		"""
		raise NotImplementedError

	@abstractmethod
	def fingerprint(self) -> dict[str, Any]:
		"""Return environment information for provenance / ledger entries.

		Typical keys include adapter name, library version, Python version,
		platform, dataset hash, and GPU determinism flags.
		"""
		raise NotImplementedError
