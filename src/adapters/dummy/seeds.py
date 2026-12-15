"""
seeds.py: the only place where SeedGuard's seeds are wired to random sources,
makes overview easier.
Every source listed in manifest.stochastic_sources must be wired here.

Can be longer/more complex if the model's library requires more setting
"""

from __future__ import annotations

import numpy as np

# hardcoded split seed, since this stochastic source is not studied 
def split_rng():
    return np.random.default_rng(np.random.SeedSequence(67))


def train_rngs(train_seed: int) -> dict:
    # spawn(2): two statistically independent streams derived from ONE seed
    init_ss, order_ss = np.random.SeedSequence(train_seed).spawn(2)
    return {
        "init": np.random.default_rng(init_ss),
        "batch_order": np.random.default_rng(order_ss),
    }


def infer_rng(infer_seed: int):
    return np.random.default_rng(np.random.SeedSequence(infer_seed))
