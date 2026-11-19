"""
schema.py: the shape of the user's YAML, validated at load time.
Used by the control plane (API) AND copied into every adapter image.

Class Spec to be updated if we change the structure of the YAML input file
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: list[int] = Field(min_length=1)
    infer: list[int] = Field(min_length=1)
    split: int = 0  # one fixed split by default; a list could come later

    @field_validator("train", "infer")
    @classmethod
    def _no_duplicates(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate seeds in {v}")
        return v


class Stopping(BaseModel):
    """Adaptive seed-sampling rule (Case 1). Read by the agent, never by the runner."""

    model_config = ConfigDict(extra="forbid")

    metric: Optional[str] = None  # defaults to the first entry of Spec.metrics
    min_seeds: int = Field(default=3, ge=1)
    max_seeds: Optional[int] = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    stability_threshold: float = Field(default=0.05, ge=0)

    @model_validator(mode="after")
    def _max_not_below_min(self) -> "Stopping":
        if self.max_seeds is not None and self.max_seeds < self.min_seeds:
            raise ValueError("max_seeds must be greater than or equal to min_seeds")
        return self


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown key (typo) = error

    adapter: str
    backbone: str
    dataset: str
    data_path: Optional[str] = None  # only for custom/private data
    hyperparameters: dict[str, float | int] = Field(default_factory=dict)
    seeds: Seeds
    metrics: list[str] = Field(min_length=1)
    stopping: Optional[Stopping] = None

    @model_validator(mode="after")
    def _stopping_metric_is_measured(self) -> "Spec":
        if (
            self.stopping
            and self.stopping.metric
            and self.stopping.metric not in self.metrics
        ):
            raise ValueError(
                f"stopping.metric {self.stopping.metric!r} must be one of metrics {self.metrics}"
            )
        return self
