"""Tests for the adapter contract and dummy adapter reproducibility."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

from adapters.base import Adapter, TrainResult
from adapters.dummy.data import synthetic_dataset
from adapters.dummy.determinism import compare_metric_dicts
from adapters.dummy.executor import DummyAdapter
from adapters.dummy.manifest import NAME, VALID_METRICS


def _config(**overrides):
	config = {
		"adapter": NAME,
		"_inline_dataset": synthetic_dataset(),
		"hyperparameters": {"epochs": 2, "top_k": 5, "test_ratio": 0.4},
		"metrics": ["recall@5", "ndcg@5", "mrr", "auc"],
	}
	config.update(overrides)
	return config


class DummyAdapterTests(unittest.TestCase):
	def setUp(self):
		self.adapter = DummyAdapter()
		self.config = _config()
		self.metrics = list(self.config["metrics"])

	def test_base_adapter_is_abstract(self):
		with self.assertRaises(TypeError):
			Adapter()

	def test_dummy_adapter_satisfies_interface(self):
		self.assertIsInstance(self.adapter, Adapter)
		self.assertEqual(self.adapter.name, NAME)
		self.assertEqual(self.adapter.valid_metrics, VALID_METRICS)
		self.assertIn("train", self.adapter.stochastic_sources)
		self.assertIn("split", self.adapter.stochastic_sources)
		self.assertEqual(self.adapter.stochastic_sources["infer"], [])

		result = self.adapter.train(self.config, train_seed=1, split_seed=0)
		self.assertIsInstance(result, TrainResult)
		self.assertIsInstance(result.checkpoint, dict)
		self.assertIsInstance(result.checkpoint_hash, str)
		self.assertEqual(len(result.checkpoint_hash), 64)
		self.assertTrue(result.learning_curve)

		scores = self.adapter.evaluate(result.checkpoint, infer_seed=7, metrics=self.metrics)
		self.assertEqual(set(scores), set(self.metrics))
		for value in scores.values():
			self.assertIsInstance(value, float)

		fingerprint = self.adapter.fingerprint()
		self.assertEqual(fingerprint["adapter"], NAME)
		self.assertIs(fingerprint["gpu_used"], False)
		self.assertEqual(fingerprint["library"], "stdlib")

	def test_same_seeds_are_reproducible(self):
		first = self.adapter.train(self.config, train_seed=3, split_seed=2)
		second = self.adapter.train(self.config, train_seed=3, split_seed=2)

		self.assertEqual(first.checkpoint_hash, second.checkpoint_hash)
		self.assertEqual(first.checkpoint["item_scores"], second.checkpoint["item_scores"])

		metrics_a = self.adapter.evaluate(first.checkpoint, infer_seed=9, metrics=self.metrics)
		metrics_b = self.adapter.evaluate(second.checkpoint, infer_seed=9, metrics=self.metrics)
		self.assertEqual(metrics_a, metrics_b)

	def test_different_train_seeds_keep_contract(self):
		result_a = self.adapter.train(self.config, train_seed=1, split_seed=0)
		result_b = self.adapter.train(self.config, train_seed=2, split_seed=0)

		self.assertNotEqual(result_a.checkpoint_hash, result_b.checkpoint_hash)

		scores_a = self.adapter.evaluate(result_a.checkpoint, infer_seed=1, metrics=self.metrics)
		scores_b = self.adapter.evaluate(result_b.checkpoint, infer_seed=1, metrics=self.metrics)

		self.assertEqual(set(scores_a), set(self.metrics))
		self.assertEqual(set(scores_b), set(self.metrics))
		for value in list(scores_a.values()) + list(scores_b.values()):
			self.assertIsInstance(value, float)

	def test_infer_seed_does_not_change_deterministic_scores(self):
		result = self.adapter.train(self.config, train_seed=4, split_seed=1)
		scores_a = self.adapter.evaluate(result.checkpoint, infer_seed=1, metrics=self.metrics)
		scores_b = self.adapter.evaluate(result.checkpoint, infer_seed=99, metrics=self.metrics)
		self.assertEqual(scores_a, scores_b)
		self.assertIs(result.checkpoint["inference_uses_seed"], False)

	def test_evaluation_returns_expected_metric_names(self):
		result = self.adapter.train(self.config, train_seed=1, split_seed=0)
		scores = self.adapter.evaluate(result.checkpoint, infer_seed=1, metrics=self.metrics)
		self.assertEqual(list(scores.keys()), self.metrics)
		for value in scores.values():
			self.assertGreaterEqual(value, 0.0)
			self.assertLessEqual(value, 1.0)

	def test_unsupported_metric_raises(self):
		result = self.adapter.train(self.config, train_seed=1, split_seed=0)
		with self.assertRaises(ValueError):
			self.adapter.evaluate(result.checkpoint, infer_seed=1, metrics=["bleu"])

	def test_invalid_hyperparameters_raise(self):
		bad_config = _config(hyperparameters={"learning_rate": 0.01})
		with self.assertRaises(ValueError):
			self.adapter.train(bad_config, train_seed=1, split_seed=0)

		bad_epochs = _config(hyperparameters={"epochs": 0})
		with self.assertRaises(ValueError):
			self.adapter.train(bad_epochs, train_seed=1, split_seed=0)

	def test_determinism_check_passes_for_dummy(self):
		result = self.adapter.train(self.config, train_seed=1, split_seed=0)
		report = self.adapter.check_determinism(
			result.checkpoint,
			infer_seed=1,
			metrics=self.metrics,
		)
		self.assertTrue(report.passed)

	def test_determinism_helper_detects_differences(self):
		report = compare_metric_dicts(
			{"recall@5": 0.5, "auc": 0.7},
			{"recall@5": 0.5, "auc": 0.71},
		)
		self.assertFalse(report.passed)
		self.assertIn("auc", report.message)

	def test_runs_with_local_sample_dataset(self):
		sample = ROOT / "data" / "sample_movie_recommendations.json"
		self.assertTrue(sample.is_file())
		config = {
			"adapter": NAME,
			"dataset": str(sample),
			"hyperparameters": {"epochs": 1},
			"metrics": ["recall@5", "auc"],
		}
		result = self.adapter.train(config, train_seed=8, split_seed=0)
		scores = self.adapter.evaluate(
			result.checkpoint,
			infer_seed=1,
			metrics=config["metrics"],
		)
		self.assertEqual(set(scores), set(config["metrics"]))
		fingerprint = self.adapter.fingerprint()
		self.assertIsNotNone(fingerprint["dataset_hash"])
		self.assertIs(fingerprint["gpu_used"], False)


if __name__ == "__main__":
	unittest.main()
