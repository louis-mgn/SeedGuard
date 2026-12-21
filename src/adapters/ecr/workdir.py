"""Private per-job working directory (port of ecr_seed.sh setup).

Keeps concurrent Mode A jobs from racing on shared ``save/redial_rec/``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from src.spec.schema import Spec

ECR_SRC = Path(os.environ.get("ECR_SRC", Path.home() / "ecr/ECR/src_emo"))
ECR_RUNS = Path(os.environ.get("ECR_RUNS", Path.home() / "ecr/seedguard_runs"))


def train_config_hash(spec: Spec) -> str:
    """Hash only what influences training (not seed lists / metrics)."""
    payload = {
        "backbone": spec.backbone,
        "dataset": spec.dataset,
        "hyperparameters": spec.hyperparameters,
        "split": spec.seeds.split,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def _relink(target: Path, link: Path) -> None:
    if link.is_symlink() or link.exists():
        link.unlink()
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def prepare_workdir(work: Path, *, ecr_src: Path | None = None) -> Path:
    """Private cwd with symlinks to shared inputs and its own ``save/redial_rec``."""
    src = ecr_src or ECR_SRC
    work = Path(work)
    (work / "save" / "redial_rec").mkdir(parents=True, exist_ok=True)

    for path in [*src.glob("*.py"), src / "data"]:
        if path.exists():
            _relink(path.resolve(), work / path.name)

    save_dir = src / "save"
    if save_dir.is_dir():
        for path in save_dir.iterdir():
            # Skip training/output dirs; only link shared checkpoints/weights.
            if path.name == "redial_rec" or path.name.startswith("train"):
                continue
            _relink(path.resolve(), work / "save" / path.name)

    for need in ("save/dialogpt", "save/roberta", "data/saved/pre"):
        if not (work / need).exists():
            raise FileNotFoundError(
                f"{work / need} missing; run the one-time ECR setup on the cluster first"
            )
    return work


def job_workdir(spec: Spec, train_seed: int, *, job_tag: str | None = None) -> Path:
    tag = job_tag or os.environ.get("SLURM_JOB_ID") or "local"
    checkpoint_id = (
        f"checkpoint_{spec.checkpoint_name}_{train_seed}"
        if spec.checkpoint_name
        else f"{train_config_hash(spec)}_seed{train_seed}"
    )
    return ECR_RUNS / f"{checkpoint_id}_{tag}"
