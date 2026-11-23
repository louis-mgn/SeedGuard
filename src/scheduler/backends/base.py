"""Scheduler backend contract (Option 2).

The experiment loop calls ``run_batch``; backends decide *how* jobs run
(in-process CLI, Slurm, …). Adapters are never imported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from src.spec.schema import Spec

# Returns True once the experiment owner asked to cancel (polled by backends).
ShouldStop = Callable[[], bool]


class ExperimentCancelled(Exception):
    """Raised by a backend after it stopped its jobs because cancel was requested."""


class Backend(Protocol):
    def run_batch(self, spec: Spec, seeds: list[int]) -> dict[int, dict[str, Any]]:
        """Run these train seeds (parallel if the backend allows).

        Must return one job dict per requested seed, including failures.
        Raises ``ExperimentCancelled`` if its ``should_stop`` hook fired.
        """
        ...


def frozen_spec_dict(spec: Spec) -> dict[str, Any]:
    """Spec as written to ``spec.yaml`` for the runner.

    Drops ``stopping`` (agent-side only) and unset optionals so images built
    from an older ``Spec`` (``extra="forbid"``) still accept the file.
    """
    return spec.model_dump(mode="json", exclude={"stopping"}, exclude_none=True)
