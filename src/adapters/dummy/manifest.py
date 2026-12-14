"""
Pure declarations. NEVER import any wrapped library here

Attention : could give for the allowed params, the expected type
and min/max values and then create a method def resolve_hyperparameters(self, spec) -> dict:
just a bit like Saad's generated code
"""

from __future__ import annotations

from src.adapters.base import Manifest

MANIFEST = Manifest(
    name="dummy",
    dataset=("synthethic"),
    backbones={
        "linear": {
            "library_model": "linear",
            "allowed_params": {
                "learning_rate": 0.05,
                "epochs": 30,
                "batch_size": 32,
                "init_scale": 1.0,
                "infer_samples": 20,
                "infer_noise": 0,
            },
        },
    },
    valid_metrics=("mse", "mae", "r2"),
    stochastic_sources={
        "split": ["train/val/test partition"],
        "train": ["weight initialization", "mini-batch order"],
        "infer": ["Gaussian noise on weights at inference (MC sampling)"],
    },
    resources={"gpus": 0, "mem": "4G", "time": "00:10:00"},
    stopping={
        "min_seeds": 3,
        "max_seeds": 5,
        "batch_size": 3,
        "stability_threshold": 0.05,
    },
)
