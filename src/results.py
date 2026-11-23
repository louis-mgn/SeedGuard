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

    def scores(self, metric: str) -> dict[str, float]:
        rows = {}
        for j in self.done:
            values = [v[metric] for v in j["metrics"].values() if metric in v]
            if values:
                rows[job_id(j)] = mean(values)
        return rows

    def stability(self) -> dict[str, dict[str, Any]]:
        out = {}
        for metric in self.metrics:
            values = list(self.scores(metric).values())
            out[metric] = (
                summarize(values)
                if len(values) >= 2
                else {
                    "mean": values[0] if values else None,
                    "std": None,
                    "stable": None,
                }
            )
        return out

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
