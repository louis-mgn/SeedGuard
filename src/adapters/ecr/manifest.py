"""ECR adapter registration: allowed backbones, metrics, and stochastic notes."""

from __future__ import annotations

from src.adapters.base import Manifest

MANIFEST = Manifest(
    name="ecr",
    dataset=("redial",),
    backbones={
        "ecr": {
            "library_model": "ecr",
            # Spec hyperparameters the API/agent may accept for this adapter.
            "allowed_params": {
                "num_train_epochs": 5,
                "max_train_steps": None,
                "context_mask": False,
            },
        },
    },
    valid_metrics=tuple(
        f"{m}@{k}"
        for m in ("recall", "recall_true", "ndcg", "mrr")
        for k in (1, 10, 50)
    )
    + ("auc",),
    stochastic_sources={
        "split": [],
        "train": ["init of new prompt parameters", "data order", "GPU non-determinism"],
        "infer": [],
    },
    resources={
        "gpus": 1,
        "mem": "48G",
        "time": "08:00:00",
        "time_evaluate": "01:00:00",
    },
    stopping={
        "min_seeds": 3,
        "max_seeds": 5,
        "batch_size": 3,
        "stability_threshold": 0.05,
    },
    evaluation_params=("context_mask",),
)
