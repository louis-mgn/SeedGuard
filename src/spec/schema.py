"""
schema.py: the shape of the user's YAML, validated at load time.
Used by the control plane (API) AND copied into every adapter image.

Class Spec to be updated if we change the structure of the YAML input file
"""
from __future__ import annotations

from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: list[int] = Field(min_length=1)
    infer: list[int] = Field(min_length=1)
    split: int = 0          # one fixed split by default; a list could come later

    @field_validator("train", "infer")
    @classmethod
    def _no_duplicates(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate seeds in {v}")
        return v


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unknown key (typo) = error

    adapter: str
    backbone: str
    dataset: str
    data_path: Optional[str] = None             # only for custom/private data
    hyperparameters: dict[str, float | int] = Field(default_factory=dict)
    seeds: Seeds
    metrics: list[str] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str) -> "Spec":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))