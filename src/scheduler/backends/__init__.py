"""Scheduler backends: where jobs are executed (local first, Slurm later)."""

from src.scheduler.backends.local import run_local_experiment

__all__ = ["run_local_experiment"]
