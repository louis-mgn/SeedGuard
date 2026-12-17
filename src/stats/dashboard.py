"""Dashboard-ready stats payloads from an ``ExperimentResult``.

The API posts these structures straight to the Streamlit helpers. The
dashboard must not recompute mean / spread / series alignment — only
render what this module returns.
"""

from __future__ import annotations

from typing import Any

from src.results import ExperimentResult
from src.stats.paired import PAIRED_CAPTION, R_CAPTION, metric_comparison
from src.stats.stability import summarize


def short_metric_label(metric: str) -> str:
    """Compact y-axis label (e.g. ``Recall@10`` → ``R@10``)."""
    replacements = (
        ("Recall_True@", "RT@"),
        ("recall_true@", "RT@"),
        ("Recall@", "R@"),
        ("recall@", "R@"),
        ("NDCG@", "N@"),
        ("ndcg@", "N@"),
        ("MRR@", "M@"),
        ("mrr@", "M@"),
    )
    label = metric
    for old, new in replacements:
        if label.startswith(old):
            return new + label[len(old) :]
    return metric


def _seed_column_key(seed_id: str) -> str:
    return f"seed:{seed_id}"


def case_table(
    result: ExperimentResult,
    *,
    leads: dict[str, float] | None = None,
    metrics: list[str] | None = None,
) -> dict[str, Any]:
    """Case-study table: one row per metric, seed columns + mean + spread.

    Optional ``leads`` (metric → claimed gain over a baseline) become an
    extra column when provided — same role as “ECR lead over UniCRS” in
    the reseeding case study.
    """
    leads = leads or {}
    chosen = metrics or result.metrics
    # Prefer a stable seed order from the first metric that has scores.
    seed_ids: list[str] = []
    for metric in chosen:
        scores = result.scores(metric)
        if scores:
            seed_ids = sorted(scores.keys(), key=lambda s: (len(s), s))
            break

    columns: list[dict[str, str]] = [{"key": "metric", "label": "METRIC"}]
    for seed_id in seed_ids:
        columns.append({"key": _seed_column_key(seed_id), "label": f"SEED {seed_id}"})
    columns.extend(
        [
            {"key": "mean", "label": "MEAN"},
            {"key": "spread", "label": "SPREAD"},
        ]
    )
    include_lead = bool(leads)
    if include_lead:
        columns.append({"key": "lead", "label": "LEAD OVER BASELINE"})

    rows: list[dict[str, Any]] = []
    for metric in chosen:
        scores = result.scores(metric)
        values = [scores[seed_id] for seed_id in seed_ids if seed_id in scores]
        row: dict[str, Any] = {"metric": metric}
        for seed_id in seed_ids:
            row[_seed_column_key(seed_id)] = scores.get(seed_id)

        if len(values) >= 2:
            summary = summarize(values)
            row["mean"] = summary["mean"]
            row["spread"] = summary["spread"]
            best = max(values)
            worst = min(values)
            row["best_keys"] = [
                _seed_column_key(seed_id)
                for seed_id in seed_ids
                if scores.get(seed_id) == best
            ]
            row["worst_keys"] = [
                _seed_column_key(seed_id)
                for seed_id in seed_ids
                if scores.get(seed_id) == worst
            ]
        elif len(values) == 1:
            row["mean"] = values[0]
            row["spread"] = 0.0
            only = _seed_column_key(seed_ids[0]) if seed_ids else None
            row["best_keys"] = [only] if only else []
            row["worst_keys"] = [only] if only else []
        else:
            row["mean"] = None
            row["spread"] = None
            row["best_keys"] = []
            row["worst_keys"] = []

        if include_lead:
            row["lead"] = leads.get(metric)
        rows.append(row)

    return {
        "experiment_id": result.id,
        "title": "Seed scores",
        "n_seeds": len(seed_ids),
        "columns": columns,
        "rows": rows,
        "caption": "Spread = best seed minus worst seed.",
    }


def lead_vs_spread(
    result: ExperimentResult,
    *,
    leads: dict[str, float] | None = None,
    baselines: dict[str, dict[str, float]] | None = None,
    metrics: list[str] | None = None,
) -> dict[str, Any]:
    """Paired horizontal-bar payload: claimed lead (or mean) vs seed spread.

    When ``leads`` is omitted, the first series is each metric's mean so
    the dashboard can still plot sensitivity without a paper baseline.

    ``baselines`` maps metric → train seed → baseline score. It is not
    filled in from ``leads``. ``comparisons`` carries R and, when every
    seed has a baseline, the mean / std / 95% CI of d.
    """
    leads = leads or {}
    baselines = baselines or {}
    chosen = metrics or result.metrics
    labels: list[str] = []
    lead_values: list[float | None] = []
    spread_values: list[float | None] = []
    mean_values: list[float | None] = []
    comparisons: list[dict[str, Any]] = []
    n_seeds = 0

    for metric in chosen:
        by_seed = result.scores(metric)
        scores = list(by_seed.values())
        n_seeds = max(n_seeds, len(scores))
        label = short_metric_label(metric)
        labels.append(label)
        if len(scores) >= 2:
            summary = summarize(scores)
            mean_values.append(summary["mean"])
            spread_values.append(summary["spread"])
        elif len(scores) == 1:
            mean_values.append(scores[0])
            spread_values.append(0.0)
        else:
            mean_values.append(None)
            spread_values.append(None)
        lead_values.append(leads.get(metric))
        comparisons.append(
            metric_comparison(
                metric,
                label,
                by_seed,
                leads.get(metric),
                baselines.get(metric),
            )
        )

    use_leads = any(value is not None for value in lead_values)
    primary_name = "lead" if use_leads else "mean"
    primary_label = (
        "ECR's lead over UniCRS (paper)" if use_leads else "Mean across seeds"
    )
    primary_values = lead_values if use_leads else mean_values

    return {
        "experiment_id": result.id,
        "title": (
            "Seed noise next to the gain ECR claims"
            if use_leads
            else "Mean score and seed spread"
        ),
        "n_seeds": n_seeds,
        "metrics": chosen,
        "labels": labels,
        "series": [
            {
                "key": primary_name,
                "label": primary_label,
                "values": primary_values,
                "color": "#3dbeb3",
            },
            {
                "key": "spread",
                "label": f"Spread from the seed alone ({n_seeds} seeds)",
                "values": spread_values,
                "color": "#f0a04b",
            },
        ],
        "comparisons": comparisons,
        "r_caption": R_CAPTION,
        "paired_caption": PAIRED_CAPTION,
    }


def dashboard_stats(
    result: ExperimentResult,
    *,
    leads: dict[str, float] | None = None,
    baselines: dict[str, dict[str, float]] | None = None,
    metrics: list[str] | None = None,
) -> dict[str, Any]:
    """Bundle table + chart payloads for one experiment."""
    return {
        "experiment_id": result.id,
        "case_table": case_table(result, leads=leads, metrics=metrics),
        "lead_vs_spread": lead_vs_spread(
            result, leads=leads, baselines=baselines, metrics=metrics
        ),
        "stability": result.stability(),
    }
