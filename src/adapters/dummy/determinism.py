"""Repeated-evaluation checks for unexpected score variation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class DeterminismReport:
	"""Result of comparing two evaluation outputs."""

	passed: bool
	message: str
	first: dict[str, float]
	second: dict[str, float]


def compare_metric_dicts(
	first: Mapping[str, float],
	second: Mapping[str, float],
	*,
	abs_tol: float = 1e-12,
) -> DeterminismReport:
	"""Compare two metric dictionaries for numerical equality.

	Used both by the live repeated-evaluation check and by unit tests that
	inject deliberately differing values.
	"""
	first_map = {str(key): float(value) for key, value in first.items()}
	second_map = {str(key): float(value) for key, value in second.items()}

	if set(first_map) != set(second_map):
		return DeterminismReport(
			passed=False,
			message=(
				"Metric keys differ between repeated evaluations: "
				f"{sorted(first_map)} vs {sorted(second_map)}."
			),
			first=first_map,
			second=second_map,
		)

	mismatches: list[str] = []
	for key in sorted(first_map):
		left = first_map[key]
		right = second_map[key]
		if abs(left - right) > abs_tol:
			mismatches.append(f"{key}: {left!r} != {right!r}")

	if mismatches:
		return DeterminismReport(
			passed=False,
			message="Repeated evaluation produced different metric values: "
			+ "; ".join(mismatches),
			first=first_map,
			second=second_map,
		)

	return DeterminismReport(
		passed=True,
		message="Repeated evaluation matched under the same conditions.",
		first=first_map,
		second=second_map,
	)


def check_repeated_evaluation(
	adapter: Any,
	checkpoint: dict[str, Any],
	infer_seed: int,
	metrics: list[str],
) -> DeterminismReport:
	"""Evaluate the same checkpoint twice and compare the metric maps."""
	first = adapter.evaluate(checkpoint, infer_seed, metrics)
	second = adapter.evaluate(checkpoint, infer_seed, metrics)
	return compare_metric_dicts(first, second)
