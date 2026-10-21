"""Explicit seed handling for the dummy adapter.

Seed roles
----------
- ``train_seed``: item-bias initialization during training.
- ``split_seed``: reproducible per-user train/test label splits.
- ``infer_seed``: accepted for API compatibility. The dummy ranker does not
  sample at inference time, so this seed does not change metric values.
"""

from __future__ import annotations

import random
from typing import Any


def require_int_seed(name: str, value: Any) -> int:
	"""Validate that ``value`` is an integer seed."""
	if isinstance(value, bool) or not isinstance(value, int):
		raise ValueError(f"'{name}' must be an integer seed, got {value!r}.")
	return value


def make_rng(seed: int) -> random.Random:
	"""Return an isolated RNG seeded with ``seed``."""
	return random.Random(seed)


def derive_seed(*parts: int) -> int:
	"""Combine integer parts into a stable 32-bit-ish seed."""
	value = 0
	for part in parts:
		value = (value * 1_000_003 + int(part)) % (2**31 - 1)
	return value
