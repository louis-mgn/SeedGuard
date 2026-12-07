"""
Dataset loading + split. Heavy imports are fine here (executor side).

Normally in this file, depending on the case, we put :
Well-known (dataset: ml-1m)
-> The adapter's data.py downloads it from the official source into a cache folder on first use

Custom/private
-> The user gives a path in the YAML. It points to a data folder on the machine or shared filesystem

Cluster without internet
-> scripts/prepare_data.py downloads it once on a connected machine and writes it to the shared filesystem,
and jobs read from there
"""

from __future__ import annotations

import hashlib
import numpy as np

from . import seeds

DATA_SEED = 12345  # hardcoded: the DATASET is fixed, only the SPLIT varies


def load_dataset():
    rng = np.random.default_rng(DATA_SEED)
    X = rng.normal(size=(600, 3))
    y = X @ np.array([3.0, -2.0, 0.5]) + rng.normal(scale=0.5, size=600)
    return X, y


def dataset_hash(X, y) -> str:
    return hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:16]


def make_split(split_seed: int, n: int):
    """60/20/20 split controlled ONLY by split_seed. Returns indices + hash."""
    idx = seeds.split_rng(split_seed).permutation(n)
    tr, va, te = (
        idx[: int(0.6 * n)],
        idx[int(0.6 * n) : int(0.8 * n)],
        idx[int(0.8 * n) :],
    )
    h = hashlib.sha256(tr.tobytes() + va.tobytes() + te.tobytes()).hexdigest()[:16]
    return tr, va, te, h
