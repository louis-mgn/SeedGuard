from __future__ import annotations

from statistics import mean
from typing import Any

from src.stats.stability import summarize


def job_id(job: dict) -> str:
    return str(job.get("checkpoint") or job.get("train_seed"))


class ExperimentResult:
    def __init__(
        self,
        id: str,
        jobs: list[dict],
        expected: int | None = None,
        status: str | None = None,
    ):
        self.id = id
        self.jobs = jobs
        self.expected = expected or len(jobs)
        self.reported_status = status

    @classmethod
    def from_detail(cls, payload: dict):
        jobs = [
            {**job["result"], "train_seed": job.get("train_seed")}
            if isinstance(job.get("result"), dict)
            else job
            for job in payload.get("jobs") or []
        ]
        return cls(
            payload.get("experiment_id") or payload.get("id", ""),
            jobs,
            payload.get("progress", {}).get("total"),
            payload.get("status"),
        )

    @classmethod
    def from_dict(cls, payload: dict):
        return cls(
            payload["id"],
            payload["jobs"],
            payload["progress"]["total"],
            payload.get("status"),
        )

    @property
    def done(self) -> list[dict]:
        return [j for j in self.jobs if j.get("status") == "completed"]

    @property
    def failed(self) -> list[dict]:
        return [j for j in self.jobs if j.get("status") == "failed"]

    @property
    def status(self) -> str:
        if self.reported_status:
            return self.reported_status
        if not self.jobs:
            return "not_started"
        if len(self.done) == self.expected:
            return "completed"
        if len(self.failed) == self.expected:
            return "failed"
        if len(self.done) + len(self.failed) < self.expected:
            return "running"
        return "partial"

    @property
    def progress(self) -> dict[str, int]:
        return {
            "total": self.expected,
            "completed": len(self.done),
            "failed": len(self.failed),
        }

    def progress_label(self) -> str:
        "Badge text: jobs done and, while the run is going, how many are left."

        done, total = len(self.done), self.expected
        left = total - done - len(self.failed)
        if self.status in ("queued", "running") and left > 0:
            return f"{done} done, up to {left} left"
        if self.status == "completed" and done + len(self.failed) < total:
            return f"{done} jobs done, stopped early"
        return f"{done} of {total} jobs done"

    @property
    def metrics(self) -> list[str]:
        return sorted(
            {m for j in self.done for v in j.get("metrics", {}).values() for m in v}
        )

    def matrix(self, metric: str) -> dict[str, dict[str, float]]:
        return {
            job_id(j): {s: v.get(metric) for s, v in j["metrics"].items()}
            for j in self.done
        }

    @property
    def infer_seeds(self) -> list[str]:
        """Every infer seed that appears in a finished job, in a stable order."""
        return sorted(
            {s for j in self.done for s in j["metrics"]}, key=lambda s: (len(s), s)
        )

    def duplicate_checkpoints(self) -> list[list[str]]:
        """Groups of finished jobs with the same checkpoint hash: one model counted more than once."""
        groups: dict[str, list[str]] = {}
        for j in self.done:
            if j.get("checkpoint_hash"):
                groups.setdefault(j["checkpoint_hash"], []).append(job_id(j))
        return [ids for ids in groups.values() if len(ids) > 1]

    @staticmethod
    def _values(job: dict, metric: str, infer_seeds: list[str] | None) -> list[float]:
        """One checkpoint's scores for a metric: every infer seed, or only the chosen ones."""
        runs = job["metrics"]
        return [
            v[metric]
            for seed, v in runs.items()
            if v.get(metric) is not None  # a missing or null score is skipped
            and (infer_seeds is None or seed in infer_seeds)
        ]

    @staticmethod
    def _summary(values: list[float]) -> dict[str, Any]:
        """summarize(), or just the mean when there are too few values to measure variation."""
        if len(values) >= 2:
            return summarize(values)
        return {"mean": values[0] if values else None, "std": None, "stable": None}

    def scores(
        self, metric: str, infer_seeds: list[str] | None = None
    ) -> dict[str, float]:
        """Score per checkpoint: the mean over all infer seeds, or over the chosen ones."""
        rows = {}
        for j in self.done:
            values = self._values(j, metric, infer_seeds)
            if values:
                rows[job_id(j)] = round(
                    mean(values), 12
                )  # drop float noise like 0.15000000000000002
        return rows

    def independent_scores(
        self, metric: str, infer_seeds: list[str] | None = None
    ) -> dict[str, float]:
        """scores(), but a checkpoint that appears more than once (same hash) counts once."""
        seen: set[str] = set()
        rows = {}
        for j in self.done:
            checkpoint = j.get("checkpoint_hash")
            if checkpoint in seen:
                continue
            values = self._values(j, metric, infer_seeds)
            if values:
                if checkpoint:
                    seen.add(checkpoint)  # only a checkpoint that scored counts as seen
                rows[job_id(j)] = round(mean(values), 12)
        return rows

    def stability(
        self, infer_seeds: list[str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Stability across checkpoints (train seeds), per metric."""
        return {
            metric: self._summary(list(self.scores(metric, infer_seeds).values()))
            for metric in self.metrics
        }

    def infer_stability(
        self, metric: str, infer_seeds: list[str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Stability across infer seeds, per checkpoint."""
        return {
            job_id(j): self._summary(self._values(j, metric, infer_seeds))
            for j in self.done
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "progress": self.progress,
            "metrics": self.metrics,
            "matrix": {m: self.matrix(m) for m in self.metrics},
            "stability": self.stability(),
            "jobs": self.jobs,
        }
