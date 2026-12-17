"""Shared helpers for the Results case-study charts."""

from __future__ import annotations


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
