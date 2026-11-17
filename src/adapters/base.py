"""
base.py: the contract every adapter must respect.

Use only standard library. The control plane (API, dashboard, scheduler) may import this file,
so it must never import numpy, torch, RecBole, etc.

abc means abstract base class and allows to implement abstract classes and library dataclasses avoid
boilerplate code such as the __init__

we include optional type hints for documentation purposes

for the input spec, the expected type has to be replaced by Spec
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.spec.schema import Spec


@dataclass(frozen=True)  # is read-only after implementation
class Manifest:
    name: str
    backbones: dict  # {"BPR": {"library_model": "BPR", "allowed_params": ["embedding_size", ...]}}
    valid_metrics: tuple
    stochastic_sources: dict  # {"split": [...], "train": [...], "infer": [...]}

    def validate_spec(self, spec: Spec) -> None:
        """Everything checkable WITHOUT the heavy library. Raises ValueError."""
        if spec.adapter != self.name:
            raise ValueError(
                f"Spec is for adapter {spec.adapter!r}, this manifest is {self.name!r}"
            )
        if spec.backbone not in self.backbones:
            raise ValueError(
                f"Backbone {spec.backbone!r} not supported by "
                f"{self.name!r}. Choose from {list(self.backbones)}"
            )
        allowed = self.backbones[spec.backbone]["allowed_params"]
        unknown = sorted(set(spec.hyperparameters) - set(allowed))
        if unknown:
            raise ValueError(
                f"Hyperparameters {unknown} not allowed for backbone "
                f"{spec.backbone!r}. Allowed: {allowed}"
            )
        bad = [m for m in spec.metrics if m not in self.valid_metrics]
        if bad:
            raise ValueError(
                f"Metrics {bad} not valid for {self.name!r}. "
                f"Valid: {list(self.valid_metrics)}"
            )

    def to_library_config(self, spec: Spec) -> dict:
        """Translate a (validated) SeedGuard spec into the wrapped library's own config."""
        self.validate_spec(spec)
        cfg = {"model": self.backbones[spec.backbone]["library_model"]}
        cfg.update(spec.hyperparameters)
        return cfg


@dataclass
class TrainResult:
    checkpoint_path: str
    checkpoint_hash: str
    split_hash: (
        str  # ties the run to the exact data partition, if we implement it like that !!
    )
    split_seed: int  # evaluate() needs it to rebuild the test set
    spec: Spec  # the config used (evaluate needs hyperparams too)
    learning_curve: list = field(default_factory=list)  # one dict per epoch
    stopped_early: bool = False


# IF WE DO EARLY STOPPING
# Called after each epoch: (epoch, metrics_dict) -> True means "stop now".
# This is how the scheduler gets partial results AND can kill a run early.
EpochCallback = Callable[[int, dict], bool]


class Adapter(ABC):
    manifest: Manifest

    # public API: validates, then delegates to the subclass
    def train(
        self,
        spec: dict,
        train_seed: int,
        split_seed: int,
        on_epoch: Optional[EpochCallback] = None,
    ) -> TrainResult:
        lib_cfg = self.manifest.to_library_config(spec)  # fails clearly
        return self._train(lib_cfg, spec, train_seed, split_seed, on_epoch)

    def evaluate(
        self, result: TrainResult, infer_seed: int, metrics: list[str]
    ) -> dict:
        bad = [m for m in metrics if m not in self.manifest.valid_metrics]
        if bad:
            raise ValueError(
                f"Metrics {bad} not valid for {self.manifest.name!r}. "
                f"Valid: {list(self.manifest.valid_metrics)}"
            )
        return self._evaluate(result, infer_seed, metrics)

    # ---- to implement in each adapter ----
    @abstractmethod
    def _train(
        self, lib_cfg, spec, train_seed, split_seed, on_epoch
    ) -> TrainResult: ...

    @abstractmethod
    def _evaluate(self, result, infer_seed, metrics) -> dict: ...

    @abstractmethod
    def fingerprint(self) -> dict:
        """Library versions, git commit, dataset hash, GPU determinism flags."""

    def build_cluster_job(
        self,
        mode: str,
        spec: Spec,
        *,
        train_seed: int | None = None,
        infer_seed: int | None = None,
        checkpoint_path: str | None = None,
        job_id: str | None = None,
    ) -> dict:
        """Build a Slurm-agent job payload for this adapter.

        The agent is transport-only: it runs ``command`` and uploads ``upload``
        files from ``workdir``. Model-specific scripts and scoring stay here.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support cluster jobs yet"
        )

    def score_uploaded(
        self, artifacts: dict, metrics: list[str]
    ) -> dict:
        """Score result files uploaded by the agent for the chosen metrics.

        ``artifacts`` maps file basenames (e.g. ``rank_dump.jsonl``) to text
        content or filesystem paths. ``metrics`` come from the experiment spec
        (backend / user selection), not from the agent.
        """
        bad = [m for m in metrics if m not in self.manifest.valid_metrics]
        if bad:
            raise ValueError(
                f"Metrics {bad} not valid for {self.manifest.name!r}. "
                f"Valid: {list(self.manifest.valid_metrics)}"
            )
        return self._score_uploaded(artifacts, metrics)

    def _score_uploaded(self, artifacts: dict, metrics: list[str]) -> dict:
        raise NotImplementedError(
            f"{type(self).__name__} does not score uploaded cluster artifacts"
        )

    # generic checks, free for every adapter
    def check_determinism(self, result, infer_seed, metrics, tol=0.0) -> dict:
        """Same checkpoint + same seed, twice. Any difference = hidden randomness."""
        a = self.evaluate(result, infer_seed, metrics)
        b = self.evaluate(result, infer_seed, metrics)
        diffs = {m: abs(a[m] - b[m]) for m in metrics}
        return {"deterministic": all(d <= tol for d in diffs.values()), "diffs": diffs}

    def check_infer_axis(self, result, metrics, seeds=(0, 1)) -> dict:
        """Different infer seeds. Identical output = the inference axis is inert."""
        a = self.evaluate(result, seeds[0], metrics)
        b = self.evaluate(result, seeds[1], metrics)
        return {"infer_axis_has_effect": any(a[m] != b[m] for m in metrics)}
