"""Scheduler backends: where jobs are executed (local first, Slurm later)."""

from src.scheduler.backends.cluster import (
    lease_job,
    start_cluster_experiment,
    submit_agent_result,
)
from src.scheduler.backends.local import run_local_experiment

__all__ = [
    "run_local_experiment",
    "start_cluster_experiment",
    "lease_job",
    "submit_agent_result",
]
