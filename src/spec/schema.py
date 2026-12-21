"""
schema.py: the shape of the user's YAML, validated at load time.
Used by the control plane (API) AND copied into every adapter image.

Class Spec to be updated if we change the structure of the YAML input file
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: list[int] = Field(default_factory=list)
    infer: list[int] = Field(default_factory=lambda: [0], min_length=1)
    split: int = 0  # one fixed split by default; a list could come later

    @field_validator("train", "infer")
    @classmethod
    def _no_duplicates(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate seeds in {v}")
        return v


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown key (typo) = error

    adapter: str
    backbone: str
    dataset: str
    mode: Literal["train", "evaluate"] = "train"
    checkpoint_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    )
    checkpoints: list[str] = Field(default_factory=list)
    hyperparameters: dict[str, bool | int | float] = Field(default_factory=dict)
    seeds: Seeds
    metrics: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_train_axis(self) -> "Spec":
        if self.mode == "evaluate":
            if not self.checkpoints:
                raise ValueError("mode 'evaluate' needs at least one checkpoint")
            if self.seeds.train:
                raise ValueError("mode 'evaluate' trains nothing: drop seeds.train")
            if self.checkpoint_name is not None:
                raise ValueError("checkpoint_name is only valid in mode 'train'")
        else:
            if self.checkpoints:
                raise ValueError("mode 'train' produces its own checkpoints")
            if not self.seeds.train:
                raise ValueError("mode 'train' needs at least one train seed")
        return self
