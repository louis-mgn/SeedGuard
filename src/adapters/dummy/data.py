"""Local dataset loading and reproducible splits for the dummy adapter.

Uses only the repository sample JSON or in-memory fixtures. No downloads.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from adapters.dummy.seeds import derive_seed, make_rng, require_int_seed


def load_dataset(path: str | Path) -> dict[str, Any]:
	"""Load a SeedGuard-style recommendation fixture from disk."""
	dataset_path = Path(path)
	if not dataset_path.is_file():
		raise ValueError(f"Dataset file not found: {dataset_path}")

	with dataset_path.open(encoding="utf-8") as handle:
		payload = json.load(handle)

	if "movies" not in payload or "users" not in payload:
		raise ValueError(
			"Dataset must contain 'movies' and 'users' keys "
			f"(got {sorted(payload)})."
		)
	if not payload["users"]:
		raise ValueError("Dataset must contain at least one user.")

	return payload


def dataset_hash(path: str | Path) -> str:
	"""Return a SHA-256 hex digest of the dataset file bytes."""
	digest = hashlib.sha256()
	with Path(path).open("rb") as handle:
		for chunk in iter(lambda: handle.read(65536), b""):
			digest.update(chunk)
	return digest.hexdigest()


def synthetic_dataset() -> dict[str, Any]:
	"""Return a tiny in-memory fixture for local tests (no disk I/O)."""
	return {
		"movies": {
			"m001": "Alpha",
			"m002": "Bravo",
			"m003": "Charlie",
			"m004": "Delta",
			"m005": "Echo",
			"m006": "Foxtrot",
		},
		"users": [
			{
				"user_id": "u1",
				"relevant_items": ["m001", "m002", "m003"],
				"disliked_items": ["m004", "m005", "m006"],
			},
			{
				"user_id": "u2",
				"relevant_items": ["m002", "m004", "m006"],
				"disliked_items": ["m001", "m003", "m005"],
			},
		],
	}


def split_user_labels(
	relevant_items: list[str],
	disliked_items: list[str],
	split_seed: int,
	test_ratio: float,
	user_id: str,
) -> dict[str, list[str]]:
	"""Split one user's labeled items into train and test sets.

	The split is driven only by ``split_seed`` (and ``user_id`` for isolation).
	"""
	require_int_seed("split_seed", split_seed)
	if not (0.0 < test_ratio < 1.0):
		raise ValueError("'test_ratio' must be strictly between 0 and 1.")

	# Use derive_seed (not Python's hash()) so splits stay stable across processes.
	user_key = sum(ord(ch) for ch in user_id)
	rng = make_rng(derive_seed(split_seed, user_key))

	positives = list(dict.fromkeys(relevant_items))
	negatives = list(dict.fromkeys(disliked_items))
	rng.shuffle(positives)
	rng.shuffle(negatives)

	def _partition(items: list[str]) -> tuple[list[str], list[str]]:
		if len(items) < 2:
			# Keep at least one item for training when the list is tiny.
			return list(items), list(items)
		cut = max(1, int(round(len(items) * test_ratio)))
		cut = min(cut, len(items) - 1)
		test_items = items[:cut]
		train_items = items[cut:]
		return train_items, test_items

	train_pos, test_pos = _partition(positives)
	train_neg, test_neg = _partition(negatives)

	return {
		"train_relevant": train_pos,
		"train_disliked": train_neg,
		"test_relevant": test_pos,
		"test_disliked": test_neg,
	}
