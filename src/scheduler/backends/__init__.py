"""Scheduler backends: where jobs are executed.

The scheduler uses the ``Backend`` protocol (``base.py``) with concrete
implementations:

- ``LocalProcessBackend`` (``process.py``) — laptop / CI smoke
- ``SlurmBackend`` (``slurm.py``) — AI-Lab login node → compute nodes

``run_local_experiment`` below is the older in-process Case-1 helper
(sync dashboard path); leave it alone when changing the backends.
"""

from src.scheduler.backends.local import run_local_experiment

__all__ = ["run_local_experiment"]
