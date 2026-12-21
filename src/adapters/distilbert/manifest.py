from __future__ import annotations
from src.adapters.base import Manifest


MANIFEST = Manifest(
    name="distilbert",
    dataset=("sst2",),
    backbones={
        "distilbert": {
            "library_model": "distilbert-base-uncased",
            "allowed_params": {
                "epochs": 2,
                "learning_rate": 2e-5,
                "train_batch_size": 32,
                "eval_batch_size": 64,
                "max_length": 64,
                "n_train": 5000,
                "n_eval": 872,
                "mc_dropout": True,
                "mc_passes": 10,
            },
        },
    },
    valid_metrics=("accuracy", "precision", "recall", "roc_auc", "f1"),
    stochastic_sources={
        "split": ["train/validation/test partition"],
        "train": [
            "classifier head initialization",
            "data shuffle",
            "dropout",
            "training batch order",
        ],
        "infer": [
            "MC-dropout masks",
            "any deliberately stochastic inference sampling",
        ],
    },
    resources={
        "gpus": 1,
        "mem": "16G",
        "time": "02:00:00",
    },
    stopping={
        "min_seeds": 8,
        "max_seeds": 12,
        "batch_size": 1,
        "stability_threshold": 0.05,
    },
    evaluation_params=(
        "eval_batch_size",
        "max_length",
        "n_eval",
        "mc_dropout",
        "mc_passes",
    ),
)
