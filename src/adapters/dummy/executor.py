"""Dummy adapter executor: minimal train / evaluate / fingerprint workflow.

Runs on a normal Windows machine with no GPU and no external downloads.
The model is a seeded item-score table updated from train labels only.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

from adapters.base import Adapter, TrainResult
from adapters.dummy import determinism as determinism_mod
from adapters.dummy.data import (
	dataset_hash,
	load_dataset,
	split_user_labels,
	synthetic_dataset,
)
from adapters.dummy.manifest import (
	ALLOWED_PARAMS,
	NAME,
	STOCHASTIC_SOURCES,
	VALID_METRICS,
	validate_hyperparameters,
)
from adapters.dummy.seeds import make_rng, require_int_seed
from metrics.auc import compute_auc
from metrics.mrr import compute_mrr
from metrics.ndcg import compute_ndcg
from metrics.recall import compute_recall

_METRIC_PATTERN = re.compile(
	r"^(?P<name>recall|ndcg|mrr|auc)(?:@(?P<k>\d+))?$",
	re.IGNORECASE,
)


class DummyAdapter(Adapter):
	"""Reference adapter that demonstrates the SeedGuard contract.

	Random sources
	--------------
	- Training seed: initializes per-item bias used during training.
	- Split seed: shuffles and partitions each user's labeled items.
	- Inference seed: accepted for API compatibility. Ranking is a pure
	  function of the checkpoint, so this seed does not change scores.
	"""

	name = NAME
	valid_metrics = list(VALID_METRICS)
	stochastic_sources = {
		key: list(value) for key, value in STOCHASTIC_SOURCES.items()
	}

	def __init__(self) -> None:
		self._dataset_hash: str | None = None

	def train(
		self,
		config: dict[str, Any],
		train_seed: int,
		split_seed: int,
	) -> TrainResult:
		train_seed = require_int_seed("train_seed", train_seed)
		split_seed = require_int_seed("split_seed", split_seed)
		hyperparameters = validate_hyperparameters(config.get("hyperparameters"))
		dataset, dataset_path, data_hash = self._resolve_dataset(config)
		self._dataset_hash = data_hash

		item_ids = sorted(dataset["movies"])
		rng = make_rng(train_seed)
		item_scores = {item_id: rng.random() for item_id in item_ids}

		splits: dict[str, dict[str, list[str]]] = {}
		for user in dataset["users"]:
			user_id = str(user["user_id"])
			splits[user_id] = split_user_labels(
				list(user.get("relevant_items", [])),
				list(user.get("disliked_items", [])),
				split_seed=split_seed,
				test_ratio=hyperparameters["test_ratio"],
				user_id=user_id,
			)

		learning_curve: list[dict[str, float]] = []
		epochs = hyperparameters["epochs"]
		for epoch in range(1, epochs + 1):
			for split in splits.values():
				for item_id in split["train_relevant"]:
					item_scores[item_id] = item_scores.get(item_id, 0.0) + 0.15
				for item_id in split["train_disliked"]:
					item_scores[item_id] = item_scores.get(item_id, 0.0) - 0.15

			mean_score = sum(item_scores.values()) / max(len(item_scores), 1)
			learning_curve.append(
				{
					"epoch": float(epoch),
					"mean_item_score": float(mean_score),
				}
			)

		checkpoint = {
			"adapter": self.name,
			"item_ids": item_ids,
			"item_scores": item_scores,
			"splits": splits,
			"train_seed": train_seed,
			"split_seed": split_seed,
			"hyperparameters": hyperparameters,
			"dataset_path": dataset_path,
			"dataset_hash": data_hash,
			# Inference is deterministic for this adapter; recorded for provenance.
			"inference_uses_seed": False,
		}
		return TrainResult(
			checkpoint=checkpoint,
			checkpoint_hash=_hash_checkpoint(checkpoint),
			learning_curve=learning_curve,
		)

	def evaluate(
		self,
		checkpoint: dict[str, Any],
		infer_seed: int,
		metrics: list[str],
	) -> dict[str, float]:
		require_int_seed("infer_seed", infer_seed)
		if not isinstance(checkpoint, dict):
			raise ValueError("checkpoint must be a dictionary.")
		if checkpoint.get("adapter") != self.name:
			raise ValueError(
				f"Checkpoint adapter {checkpoint.get('adapter')!r} does not "
				f"match {self.name!r}."
			)
		if not metrics:
			raise ValueError("At least one metric must be requested.")

		# Infer seed is intentionally unused for scoring. Touching it keeps the
		# API honest without implying a causal effect on the returned values.
		_ = infer_seed

		parsed_metrics = [self._parse_metric(name) for name in metrics]
		item_scores = {
			str(item_id): float(score)
			for item_id, score in checkpoint["item_scores"].items()
		}
		splits = checkpoint["splits"]

		totals = {name: 0.0 for name in metrics}
		user_count = 0

		for split in splits.values():
			ranked = _rank_items(item_scores)
			test_relevant = list(split["test_relevant"])
			test_disliked = list(split["test_disliked"])
			user_count += 1

			for original_name, metric_name, k in parsed_metrics:
				if metric_name == "recall":
					value = compute_recall(ranked, test_relevant, k=k)
				elif metric_name == "ndcg":
					value = compute_ndcg(ranked, test_relevant, k=k)
				elif metric_name == "mrr":
					value = compute_mrr(ranked, test_relevant, k=k)
				elif metric_name == "auc":
					value = compute_auc(item_scores, test_relevant, test_disliked)
				else:  # pragma: no cover - guarded by _parse_metric
					raise ValueError(f"Unsupported metric: {original_name}")
				totals[original_name] += float(value)

		if user_count == 0:
			raise ValueError("Checkpoint contains no evaluation users.")

		return {
			name: totals[name] / user_count
			for name in metrics
		}

	def fingerprint(self) -> dict[str, Any]:
		return {
			"adapter": self.name,
			"library": "stdlib",
			"python": platform.python_version(),
			"platform": platform.platform(),
			"gpu_used": False,
			"dataset_hash": self._dataset_hash,
			"git_commit": None,
			"container_digest": None,
			"stochastic_sources": dict(self.stochastic_sources),
			"allowed_params": sorted(ALLOWED_PARAMS),
		}

	def check_determinism(
		self,
		checkpoint: dict[str, Any],
		infer_seed: int,
		metrics: list[str],
	) -> determinism_mod.DeterminismReport:
		"""Evaluate the same checkpoint twice and report whether scores match."""
		return determinism_mod.check_repeated_evaluation(
			self,
			checkpoint,
			infer_seed,
			metrics,
		)

	def _parse_metric(self, metric: str) -> tuple[str, str, int | None]:
		if metric not in self.valid_metrics:
			raise ValueError(
				f"Unsupported metric {metric!r} for adapter '{self.name}'. "
				f"Valid metrics: {self.valid_metrics}."
			)
		match = _METRIC_PATTERN.fullmatch(metric)
		if match is None:
			raise ValueError(f"Cannot parse metric name: {metric!r}.")

		name = match.group("name").lower()
		k_raw = match.group("k")
		k = int(k_raw) if k_raw is not None else None
		if name == "auc" and k is not None:
			raise ValueError("Metric 'auc' does not accept an @k cutoff.")
		return metric, name, k

	def _resolve_dataset(
		self,
		config: dict[str, Any],
	) -> tuple[dict[str, Any], str | None, str]:
		if "_inline_dataset" in config:
			payload = config["_inline_dataset"]
			if not isinstance(payload, dict):
				raise ValueError("'_inline_dataset' must be a dictionary.")
			encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
			return payload, None, hashlib.sha256(encoded).hexdigest()

		dataset_value = config.get("dataset")
		if not dataset_value:
			raise ValueError(
				"Config must provide 'dataset' (file path) or '_inline_dataset'."
			)

		dataset_path = Path(dataset_value)
		if not dataset_path.is_file():
			# Allow paths relative to the SeedGuard project root.
			project_root = Path(__file__).resolve().parents[3]
			candidate = project_root / dataset_value
			if candidate.is_file():
				dataset_path = candidate
			else:
				raise ValueError(f"Dataset file not found: {dataset_value}")

		payload = load_dataset(dataset_path)
		return payload, str(dataset_path), dataset_hash(dataset_path)


def _rank_items(item_scores: dict[str, float]) -> list[str]:
	return [
		item_id
		for item_id, _score in sorted(
			item_scores.items(),
			key=lambda pair: (-pair[1], pair[0]),
		)
	]


def _hash_checkpoint(checkpoint: dict[str, Any]) -> str:
	payload = json.dumps(checkpoint, sort_keys=True, separators=(",", ":"))
	return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_from_config(config_path: str | Path) -> list[dict[str, Any]]:
	"""Minimal local demo: train × evaluate over seeds from a YAML config.

	This is not a full job runner. Teammates own orchestration and result
	persistence under ``results/``.
	"""
	try:
		import yaml
	except ImportError as exc:  # pragma: no cover - dependency listed in requirements
		raise RuntimeError(
			"PyYAML is required to load config files. "
			"Install dependencies with: pip install -r requirements.txt"
		) from exc

	path = Path(config_path)
	with path.open(encoding="utf-8") as handle:
		config = yaml.safe_load(handle)

	if not isinstance(config, dict):
		raise ValueError(f"Config file must contain a mapping: {path}")
	if config.get("adapter", NAME) != NAME:
		raise ValueError(
			f"Config adapter {config.get('adapter')!r} is not '{NAME}'."
		)

	seeds = config.get("seeds") or {}
	train_seeds = list(seeds.get("train") or [])
	infer_seeds = list(seeds.get("infer") or [])
	split_seed = seeds.get("split", 0)
	metrics = list(config.get("metrics") or [])

	if not train_seeds:
		raise ValueError("Config seeds.train must contain at least one seed.")
	if not infer_seeds:
		raise ValueError("Config seeds.infer must contain at least one seed.")
	if not metrics:
		raise ValueError("Config metrics must contain at least one metric.")

	adapter = DummyAdapter()
	rows: list[dict[str, Any]] = []

	for train_seed in train_seeds:
		train_result = adapter.train(config, int(train_seed), int(split_seed))
		determinism = adapter.check_determinism(
			train_result.checkpoint,
			int(infer_seeds[0]),
			metrics,
		)
		for infer_seed in infer_seeds:
			metric_values = adapter.evaluate(
				train_result.checkpoint,
				int(infer_seed),
				metrics,
			)
			rows.append(
				{
					"train_seed": int(train_seed),
					"split_seed": int(split_seed),
					"infer_seed": int(infer_seed),
					"checkpoint_hash": train_result.checkpoint_hash,
					"metrics": metric_values,
					"determinism_check": determinism.passed,
					"fingerprint": adapter.fingerprint(),
				}
			)

	return rows


def main(argv: list[str] | None = None) -> int:
	"""CLI entry: ``python -m adapters.dummy.executor [config.yaml]``."""
	args = list(sys.argv[1:] if argv is None else argv)
	project_root = Path(__file__).resolve().parents[3]
	config_path = Path(args[0]) if args else project_root / "config.yaml"
	if not config_path.is_file():
		candidate = project_root / config_path
		if candidate.is_file():
			config_path = candidate

	rows = run_from_config(config_path)
	print(json.dumps(rows, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
