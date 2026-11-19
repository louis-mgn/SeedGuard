"""
Pure declarations. NEVER import any wrapped library here

Attention : could give for the allowed params, the expected type
and min/max values and then create a method def resolve_hyperparameters(self, spec) -> dict:
just a bit like Saad's generated code
"""

from src.adapters.base import Manifest

MANIFEST = Manifest(
    name="dummy",
    backbones={
        "linear": {
            "library_model": "linear",
            "allowed_params": [
                "learning_rate",
                "epochs",
                "batch_size",
                "init_scale",
                "infer_samples",
                "infer_noise",
            ],
        },
    },
    valid_metrics=("mse", "mae", "r2"),
    stochastic_sources={
        "split": ["train/val/test partition"],
        "train": ["weight initialization", "mini-batch order"],
        "infer": ["Gaussian noise on weights at inference (MC sampling)"],
    },
    resources={"gpus": 1, "mem": "4G", "time": "00:15:00"},
)
