"""Snapshot of the original Mode-B ECR executor (adapter calls sbatch itself).

Kept for reference. The agent uses ``executor.py`` (Mode A: local subprocess
inside the container). Do not import this from the runner.
"""

from __future__ import annotations

# Copied from the pushed fix/functional_slice executor before Mode A work.
import glob
import hashlib
import json
import os
import subprocess
from pathlib import Path

from src.adapters.base import Adapter, TrainResult
from src.metrics.auc import compute_auc
from src.metrics.mrr import compute_mrr
from src.metrics.ndcg import compute_ndcg
from src.metrics.recall import compute_recall
from .manifest import MANIFEST

ECR_SRC = Path(os.environ.get("ECR_SRC", Path.home() / "ecr/ECR/src_emo"))
ECR_SIF = os.environ.get("ECR_SIF", str(Path.home() / "ecr/ecr.sif"))
ECR_RUNS = Path(os.environ.get("ECR_RUNS", Path.home() / "ecr/seedguard_runs"))
LAUNCHER = os.environ.get("ECR_LAUNCHER", "slurm")

FLAGS = [
    "--dataset",
    "redial_gen",
    "--n_prefix_rec",
    "10",
    "--per_device_train_batch_size",
    "16",
    "--gradient_accumulation_steps",
    "8",
    "--per_device_eval_batch_size",
    "32",
    "--context_max_length",
    "200",
    "--prompt_max_length",
    "200",
    "--entity_max_length",
    "32",
    "--num_warmup_steps",
    "530",
    "--learning_rate",
    "1e-4",
    "--like_score",
    "2.0",
    "--dislike_score",
    "1.0",
    "--notsay_score",
    "0.5",
    "--weighted_loss",
    "--nei_mer",
    "--use_sentiment",
]

METRICS = {
    "recall": compute_recall,
    "recall_true": compute_recall,
    "ndcg": compute_ndcg,
    "mrr": compute_mrr,
}


def run_ecr(args, log):
    (ECR_SRC / "save/redial_rec").mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "WANDB_MODE": "offline",
        "SINGULARITYENV_WANDB_MODE": "offline",
        "SINGULARITYENV_PYTHONNOUSERSITE": "1",
    }
    if LAUNCHER == "slurm":
        inner = " ".join(
            [
                "singularity",
                "exec",
                "--nv",
                "--pwd",
                str(ECR_SRC),
                ECR_SIF,
                "python",
                "train_rec.py",
                *FLAGS,
                *args,
            ]
        )
        subprocess.run(
            [
                "sbatch",
                "--wait",
                "--gres=gpu:1",
                "--mem=48G",
                "--time=08:00:00",
                f"--output={log}",
                f"--wrap={inner}",
            ],
            check=True,
            env=env,
        )
    else:
        with open(log, "w") as f:
            subprocess.run(
                [os.environ.get("ECR_PYTHON", "python"), "train_rec.py", *FLAGS, *args],
                check=True,
                env=env,
                cwd=ECR_SRC,
                stdout=f,
                stderr=subprocess.STDOUT,
            )


def score(rows, names):
    out = {}
    for name in names:
        if name == "auc":
            out[name] = compute_auc(
                {i: r["score"] for i, r in enumerate(rows)},
                [i for i, r in enumerate(rows) if r["sent"] == 1],
                [i for i, r in enumerate(rows) if r["sent"] == 0],
            )
            continue
        metric, k = name.split("@")
        subset = (
            [r for r in rows if r["sent"] == 1] if metric == "recall_true" else rows
        )
        out[name] = sum(
            METRICS[metric](r["ranks"], [r["label"]], int(k)) for r in subset
        ) / len(subset)
    return out


class ECRAdapter(Adapter):
    manifest = MANIFEST

    def _train(self, lib_cfg, spec, train_seed, split_seed, on_epoch):
        hp = spec.hyperparameters
        run = ECR_RUNS / f"seed{train_seed}"
        run.mkdir(parents=True, exist_ok=True)
        args = [
            "--prompt_encoder",
            "data/saved/pre/",
            "--output_dir",
            str(run / "ckpt"),
            "--seed",
            str(train_seed),
            "--num_train_epochs",
            str(int(hp.get("num_train_epochs", 5))),
        ]
        if "max_train_steps" in hp:
            args += ["--max_train_steps", str(int(hp["max_train_steps"]))]
        run_ecr(args, run / "train.log")
        ckpt = sorted(glob.glob(f"{run}/ckpt*/best/model.pt")) or sorted(
            glob.glob(f"{run}/ckpt*/final/model.pt")
        )
        ckpt_hash = hashlib.sha256(Path(ckpt[-1]).read_bytes()).hexdigest()[:16]
        return TrainResult(
            os.path.dirname(ckpt[-1]), ckpt_hash, "redial", split_seed, spec
        )

    def _evaluate(self, result, infer_seed, metrics):
        run = ECR_RUNS / f"eval_{result.checkpoint_hash}"
        run.mkdir(parents=True, exist_ok=True)
        args = [
            "--test",
            "--prompt_encoder",
            result.checkpoint_path,
            "--output_dir",
            str(run / "tmp"),
            "--seed",
            str(infer_seed),
        ]
        if result.spec.hyperparameters.get("context_mask"):
            args.append("--context_mask")
        run_ecr(args, run / "eval.log")
        with open(ECR_SRC / "save/redial_rec/rank_dump.jsonl") as f:
            return score([json.loads(line) for line in f], metrics)

    def fingerprint(self):
        commit = subprocess.run(
            ["git", "-C", str(ECR_SRC), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return {
            "adapter": "ecr",
            "ecr_commit": commit,
            "sif": ECR_SIF,
            "launcher": LAUNCHER,
        }


ADAPTER = ECRAdapter
