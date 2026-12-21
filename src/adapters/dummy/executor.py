from __future__ import annotations

import hashlib
import os
import platform
import numpy as np

from src.adapters.base import Adapter, TrainResult
from src.spec.checkpoints import ROOT as ARTIFACT_ROOT
from .manifest import MANIFEST
from . import data, seeds

ARTIFACT_DIR = ARTIFACT_ROOT / MANIFEST.name


class DummyAdapter(Adapter):
    manifest = MANIFEST

    def _train(self, lib_cfg, spec, train_seed, split_seed, on_epoch):
        hp = spec.hyperparameters
        lr, epochs = hp.get("learning_rate", 0.05), int(hp.get("epochs", 30))
        bs, scale = int(hp.get("batch_size", 32)), hp.get("init_scale", 1.0)

        X, y = data.load_dataset()
        tr, va, _, split_hash = data.make_split(len(X))
        rngs = seeds.train_rngs(train_seed)

        w = rngs["init"].normal(scale=scale, size=X.shape[1])  # SOURCE: init
        curve, stopped = [], False
        for epoch in range(epochs):
            order = rngs["batch_order"].permutation(tr)  # SOURCE: batch order
            for i in range(0, len(order), bs):
                b = order[i : i + bs]
                grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
                w -= lr * grad
            row = {
                "epoch": epoch,
                "train_mse": float(np.mean((X[tr] @ w - y[tr]) ** 2)),
                "val_mse": float(np.mean((X[va] @ w - y[va]) ** 2)),
            }
            curve.append(row)
            if on_epoch and on_epoch(epoch, row):  # partial results
                stopped = True
                break

        ckpt_hash = hashlib.sha256(w.tobytes()).hexdigest()[:16]
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        checkpoint_id = (
            f"checkpoint_{spec.checkpoint_name}_{train_seed}"
            if spec.checkpoint_name
            else ckpt_hash
        )
        path = os.path.join(ARTIFACT_DIR, f"{checkpoint_id}.npy")
        if os.path.exists(path):
            if not np.array_equal(np.load(path), w):
                raise RuntimeError(
                    f"checkpoint name {checkpoint_id!r} already identifies "
                    "different model weights"
                )
        else:
            np.save(path, w)
        return TrainResult(
            path, ckpt_hash, split_hash, split_seed, spec, curve, stopped
        )

    def load(self, spec, checkpoint):
        path = ARTIFACT_DIR / checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"no checkpoint {checkpoint!r} in {ARTIFACT_DIR}")
        checkpoint_hash = hashlib.sha256(np.load(path).tobytes()).hexdigest()[:16]
        return TrainResult(str(path), checkpoint_hash, "", spec.seeds.split, spec)

    def _evaluate(self, result, infer_seed, metrics):
        hp = result.spec.hyperparameters
        k, noise = (
            int(hp.get("infer_samples", 20)),
            hp.get("infer_noise", 0),
        )  # 0.1 to have inference variation

        X, y = data.load_dataset()
        _, _, te, _ = data.make_split(len(X))
        w = np.load(result.checkpoint_path)
        rng = seeds.infer_rng(infer_seed)

        draws = k if (k > 0 and noise > 0) else 1  # noise off => deterministic
        out = {m: [] for m in metrics}
        for _ in range(draws):
            wn = w + (
                rng.normal(scale=noise, size=w.shape) if draws > 1 else 0
            )  # SOURCE
            pred, true = X[te] @ wn, y[te]
            res = true - pred
            vals = {
                "mse": np.mean(res**2),
                "mae": np.mean(np.abs(res)),
                "r2": 1 - np.sum(res**2) / np.sum((true - true.mean()) ** 2),
            }
            for m in metrics:
                out[m].append(vals[m])
        return {m: float(np.mean(v)) for m, v in out.items()}

    def fingerprint(self):
        X, y = data.load_dataset()
        return {
            "adapter": "toy",
            "numpy": np.__version__,
            "python": platform.python_version(),
            "dataset_hash": data.dataset_hash(X, y),
            "gpu_determinism_flags": "n/a (CPU only)",
        }


ADAPTER = DummyAdapter  # convention: the runner finds the adapter through this name
