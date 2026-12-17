"""Fill per-seed baseline cells from another finished experiment."""

from __future__ import annotations

from typing import Any

from src.results import ExperimentResult


def align_baseline_scores(
    current: ExperimentResult,
    baseline: ExperimentResult,
    metrics: list[str],
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Copy the baseline run's per-seed scores onto the current run's grid.

    Uses the same aggregation as ``ExperimentResult.scores`` (mean over infer
    seeds / checkpoint metrics). Seeds or metrics the baseline lacks are
    omitted so the Results partial-row rule still applies.

    Returns
    -------
    cells
        ``metric → seed_id → score`` for every cell the baseline can fill.
    notes
        Short human-readable gaps (missing metrics or seeds).
    """
    cells: dict[str, dict[str, float]] = {}
    notes: list[str] = []
    missing_metrics: list[str] = []

    for metric in metrics:
        current_scores = current.scores(metric)
        baseline_scores = baseline.scores(metric)
        if not current_scores:
            cells[metric] = {}
            continue
        if not baseline_scores:
            missing_metrics.append(metric)
            cells[metric] = {}
            continue

        row: dict[str, float] = {}
        missing_seeds: list[str] = []
        for seed_id in sorted(
            current_scores, key=lambda value: (len(value), value)
        ):
            if seed_id in baseline_scores:
                row[seed_id] = float(baseline_scores[seed_id])
            else:
                missing_seeds.append(seed_id)
        cells[metric] = row
        if missing_seeds:
            notes.append(
                f"{metric}: baseline missing seed"
                f"{'' if len(missing_seeds) == 1 else 's'} "
                f"{', '.join(missing_seeds)}"
            )

    if missing_metrics:
        notes.append(
            "baseline has no scores for: " + ", ".join(missing_metrics)
        )
    return cells, notes


def baseline_option_label(row: dict[str, Any]) -> str:
    """One line for the Results baseline-run picker."""
    created = str(row.get("created_at") or "")[:16].replace("T", " ")
    adapter = row.get("adapter") or "?"
    backbone = row.get("backbone") or "?"
    experiment_id = str(row.get("experiment_id") or "")
    short = experiment_id[:8] if experiment_id else "?"
    return f"{created} · {adapter}/{backbone} · {short}"
