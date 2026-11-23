"""Score ECR rank dumps (Patch 7 format) with SeedGuard metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.metrics.auc import compute_auc
from src.metrics.mrr import compute_mrr
from src.metrics.ndcg import compute_ndcg
from src.metrics.recall import compute_recall

METRICS = {
    "recall": compute_recall,
    "recall_true": compute_recall,
    "ndcg": compute_ndcg,
    "mrr": compute_mrr,
}


def load_rank_rows(path: Path, *, phase: int | None = 1) -> list[dict[str, Any]]:
    """Load ``rank_dump.jsonl``. Default ``phase=1`` keeps test rows only."""
    if not path.is_file():
        raise FileNotFoundError(
            f"rank dump missing: {path}. Apply Patch 7 (see src/adapters/ecr/PATCHES.md) "
            "or set ECR_RANK_DUMP to the dump path."
        )
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if phase is not None and "phase" in row and int(row["phase"]) != phase:
            continue
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no usable rows (phase={phase})")
    return rows


def score_rows(rows: list[dict[str, Any]], names: list[str]) -> dict[str, float]:
    """Compute SeedGuard metric names (e.g. ``recall@10``, ``auc``) from dump rows."""
    out: dict[str, float] = {}
    for name in names:
        if name == "auc":
            out[name] = float(
                compute_auc(
                    {i: r["score"] for i, r in enumerate(rows)},
                    [i for i, r in enumerate(rows) if r.get("sent") == 1],
                    [i for i, r in enumerate(rows) if r.get("sent") == 0],
                )
            )
            continue
        metric, k = name.split("@")
        subset = (
            [r for r in rows if r.get("sent") == 1] if metric == "recall_true" else rows
        )
        if not subset:
            out[name] = 0.0
            continue
        if "ranks" not in subset[0]:
            raise ValueError(
                "rank dump rows lack 'ranks'; Patch 7 must write top-k rankings"
            )
        out[name] = sum(
            METRICS[metric](r["ranks"], [r["label"]], int(k)) for r in subset
        ) / len(subset)
    return out
