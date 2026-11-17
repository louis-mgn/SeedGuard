"""
schema.py: the shape of the user's YAML, validated at load time.
Used by the control plane (API) AND copied into every adapter image.

Class Spec to be updated if we change the structure of the YAML input file
"""

from __future__ import annotations

from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: list[int] = Field(default_factory=list)
    infer: list[int] = Field(min_length=1)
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
    data_path: Optional[str] = None  # only for custom/private data
    mode: Literal["train", "evaluate"] = "train"
    checkpoints: list[str] = Field(default_factory=list)
    hyperparameters: dict[str, bool | int | float | str] = Field(default_factory=dict)
    seeds: Seeds
    metrics: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_train_axis(self) -> "Spec":
        if self.mode == "evaluate":
            if not self.checkpoints:
                raise ValueError("mode 'evaluate' needs at least one checkpoint")
            if self.seeds.train:
                raise ValueError("mode 'evaluate' trains nothing: drop seeds.train")
        else:
            if self.checkpoints:
                raise ValueError("mode 'train' produces its own checkpoints")
            if not self.seeds.train:
                raise ValueError("mode 'train' needs at least one train seed")
        return self

    @classmethod
    def from_text(cls, text: str) -> "Spec":
        return cls.model_validate(yaml.safe_load(text))

    @classmethod
    def from_yaml(cls, path: str) -> "Spec":
        with open(path) as f:
            return cls.from_text(f.read())
