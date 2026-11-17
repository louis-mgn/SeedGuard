"""Cluster / Slurm scheduler backend.

Enqueues adapter-built agent jobs, leases them to the transport agent, and on
result upload runs ``finalize_cluster_result`` (adapter scoring + fingerprint).
Train completion enqueues evaluate jobs with the discovered checkpoint path.
Completed train seeds are written as ``seed<N>.json`` like the local backend.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from runner.run import build_cluster_jobs, finalize_cluster_result, load_adapter
from src.adapters.base import Adapter
from src.spec.schema import Spec

_LOCK = threading.Lock()


@dataclass
class SeedProgress:
    train_seed: int
    checkpoint_path: str | None = None
    checkpoint_hash: str | None = None
    fingerprint: dict[str, Any] | None = None
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    eval_job_ids: set[str] = field(default_factory=set)
    finished_eval_ids: set[str] = field(default_factory=set)
    train_job_id: str | None = None
    status: str = "pending"
    error: str | None = None


@dataclass
class ClusterExperiment:
    experiment_id: str
    out_dir: Path
    spec: Spec
    adapter_name: str
    pending: deque[dict[str, Any]] = field(default_factory=deque)
    leased: dict[str, dict[str, Any]] = field(default_factory=dict)
    seeds: dict[int, SeedProgress] = field(default_factory=dict)
    done_seeds: dict[int, dict[str, Any]] = field(default_factory=dict)


_EXPERIMENTS: dict[str, ClusterExperiment] = {}
_JOB_INDEX: dict[str, str] = {}  # job_id -> experiment_id


def reset_cluster_state() -> None:
    """Clear in-memory queue (tests)."""
    with _LOCK:
        _EXPERIMENTS.clear()
        _JOB_INDEX.clear()


def _write_seed(out_dir: Path, train_seed: int, job: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seed{train_seed}.json"
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return path


def _parse_checkpoint(artifacts: dict[str, Any]) -> tuple[str | None, str | None]:
    raw = artifacts.get("checkpoint.json")
    if raw is None:
        return None, None
    if isinstance(raw, (str, Path)) and Path(str(raw)).is_file():
        text = Path(str(raw)).read_text(encoding="utf-8")
    else:
        text = str(raw)
    data = json.loads(text)
    return data.get("checkpoint_path"), data.get("checkpoint_hash")


def start_cluster_experiment(
    adapter: Adapter,
    spec: Spec,
    out_dir: str | Path,
    *,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Queue train jobs for every train seed; agent leases them later."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    exp_id = experiment_id or out_path.name
    (out_path / "spec.json").write_text(
        spec.model_dump_json(indent=2), encoding="utf-8"
    )

    exp = ClusterExperiment(
        experiment_id=exp_id,
        out_dir=out_path,
        spec=spec,
        adapter_name=spec.adapter,
    )

    queued: list[str] = []
    for train_seed in spec.seeds.train:
        progress = SeedProgress(train_seed=train_seed)
        jobs = build_cluster_jobs(adapter, spec, train_seed)
        for job in jobs:
            job = {
                **job,
                "experiment_id": exp_id,
                "train_seed": train_seed,
                "split_seed": spec.seeds.split,
            }
            progress.train_job_id = job["job_id"]
            progress.status = "train_queued"
            exp.pending.append(job)
            queued.append(job["job_id"])
            with _LOCK:
                _JOB_INDEX[job["job_id"]] = exp_id
        exp.seeds[train_seed] = progress

    with _LOCK:
        _EXPERIMENTS[exp_id] = exp

    return {
        "experiment_id": exp_id,
        "output_dir": str(out_path),
        "backend": "cluster",
        "queued_jobs": queued,
        "seeds_run": list(spec.seeds.train),
        "stopped": False,
        "stop_info": {"reason": "awaiting_cluster_agent"},
    }


def lease_job() -> dict[str, Any] | None:
    """Hand the next pending job to the Slurm agent (FIFO across experiments)."""
    with _LOCK:
        for exp in _EXPERIMENTS.values():
            if not exp.pending:
                continue
            job = exp.pending.popleft()
            exp.leased[job["job_id"]] = job
            # Agent payload: transport fields only (+ ids the agent echoes back).
            return {
                "job_id": job["job_id"],
                "mode": job.get("mode"),
                "command": job["command"],
                "workdir": job["workdir"],
                "upload": list(job.get("upload") or []),
                "train_seed": job.get("train_seed"),
                "infer_seed": job.get("infer_seed"),
                "experiment_id": job.get("experiment_id"),
            }
    return None


def _finish_seed(exp: ClusterExperiment, progress: SeedProgress) -> dict[str, Any]:
    if progress.error:
        record = {
            "train_seed": progress.train_seed,
            "split_seed": exp.spec.seeds.split,
            "status": "failed",
            "error": progress.error,
            "fingerprint": progress.fingerprint,
            "checkpoint_path": progress.checkpoint_path,
            "checkpoint_hash": progress.checkpoint_hash,
            "metrics": progress.metrics,
        }
    else:
        record = {
            "train_seed": progress.train_seed,
            "split_seed": exp.spec.seeds.split,
            "status": "completed",
            "fingerprint": progress.fingerprint,
            "checkpoint_path": progress.checkpoint_path,
            "checkpoint_hash": progress.checkpoint_hash,
            "metrics": dict(progress.metrics),
        }
    progress.status = record["status"]
    exp.done_seeds[progress.train_seed] = record
    _write_seed(exp.out_dir, progress.train_seed, record)
    return record


def submit_agent_result(job_id: str, agent_result: dict[str, Any]) -> dict[str, Any]:
    """Finalize an uploaded agent result and orchestrate train → evaluate."""
    with _LOCK:
        exp_id = _JOB_INDEX.get(job_id)
        if exp_id is None or exp_id not in _EXPERIMENTS:
            raise KeyError(f"unknown job_id {job_id!r}")
        exp = _EXPERIMENTS[exp_id]
        job = exp.leased.pop(job_id, None)
        if job is None:
            # Allow posting a result for a job still conceptually owned by this exp.
            for pending_job in list(exp.pending):
                if pending_job["job_id"] == job_id:
                    exp.pending.remove(pending_job)
                    job = pending_job
                    break
        if job is None:
            raise KeyError(f"job {job_id!r} is not leased")

    adapter = load_adapter(exp.adapter_name)
    payload = {**agent_result, "job_id": job_id, "mode": job.get("mode")}
    if "infer_seed" not in payload and job.get("infer_seed") is not None:
        payload["infer_seed"] = job["infer_seed"]

    finalized = finalize_cluster_result(
        adapter,
        exp.spec,
        payload,
        infer_seed=job.get("infer_seed"),
    )

    train_seed = int(job["train_seed"])
    progress = exp.seeds[train_seed]
    response: dict[str, Any] = {
        "job_id": job_id,
        "experiment_id": exp.experiment_id,
        "finalized": finalized,
        "enqueued": [],
        "seed_record": None,
    }

    if job.get("mode") == "train":
        if finalized.get("status") != "completed":
            progress.status = "failed"
            progress.error = finalized.get("error", "train failed")
            progress.fingerprint = finalized.get("fingerprint")
            response["seed_record"] = _finish_seed(exp, progress)
            return response

        artifacts = agent_result.get("artifacts") or {}
        checkpoint_path, checkpoint_hash = _parse_checkpoint(artifacts)
        if not checkpoint_path:
            # Prefer explicit artifact; fall back to workdir convention from job.
            checkpoint_path = job.get("checkpoint_path") or agent_result.get(
                "checkpoint_path"
            )
        if not checkpoint_path:
            progress.status = "failed"
            progress.error = "train result missing checkpoint.json / checkpoint_path"
            progress.fingerprint = finalized.get("fingerprint")
            response["seed_record"] = _finish_seed(exp, progress)
            return response

        progress.checkpoint_path = checkpoint_path
        progress.checkpoint_hash = checkpoint_hash
        progress.fingerprint = finalized.get("fingerprint")
        progress.status = "evaluating"

        eval_jobs = build_cluster_jobs(
            adapter,
            exp.spec,
            train_seed,
            checkpoint_path=checkpoint_path,
        )
        with _LOCK:
            for eval_job in eval_jobs:
                eval_job = {
                    **eval_job,
                    "experiment_id": exp.experiment_id,
                    "train_seed": train_seed,
                    "split_seed": exp.spec.seeds.split,
                    "checkpoint_hash": checkpoint_hash,
                }
                progress.eval_job_ids.add(eval_job["job_id"])
                exp.pending.append(eval_job)
                _JOB_INDEX[eval_job["job_id"]] = exp.experiment_id
                response["enqueued"].append(eval_job["job_id"])
        return response

    if job.get("mode") == "evaluate":
        infer_key = str(job.get("infer_seed"))
        if finalized.get("status") != "completed":
            progress.status = "failed"
            progress.error = finalized.get("error", "evaluate failed")
            progress.finished_eval_ids.add(job_id)
            response["seed_record"] = _finish_seed(exp, progress)
            return response

        metrics = finalized.get("metrics") or {}
        if infer_key in metrics:
            progress.metrics[infer_key] = metrics[infer_key]
        elif metrics:
            # finalize may use a single key; take the only values dict.
            progress.metrics[infer_key] = next(iter(metrics.values()))
        if finalized.get("fingerprint"):
            progress.fingerprint = finalized["fingerprint"]
        progress.finished_eval_ids.add(job_id)

        if (
            progress.eval_job_ids
            and progress.finished_eval_ids >= progress.eval_job_ids
        ):
            response["seed_record"] = _finish_seed(exp, progress)
        return response

    raise ValueError(f"unsupported job mode {job.get('mode')!r}")


def get_cluster_experiment(experiment_id: str) -> ClusterExperiment | None:
    with _LOCK:
        return _EXPERIMENTS.get(experiment_id)
