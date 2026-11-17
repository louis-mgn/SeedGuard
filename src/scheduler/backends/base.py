"""Scheduler backend contract (Option 2).

The experiment loop calls ``run_batch``; backends decide *how* jobs run
(in-process CLI, Slurm, …). Adapters are never imported here.
"""

from __future__ import annotations

from typing import Any, Protocol

from src.spec.schema import Spec


class Backend(Protocol):
    def run_batch(self, spec: Spec, seeds: list[int]) -> dict[int, dict[str, Any]]:
        """Run these train seeds (parallel if the backend allows).

        Must return one job dict per requested seed, including failures.
        """
        ...
