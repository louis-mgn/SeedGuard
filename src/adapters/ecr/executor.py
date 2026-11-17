"""ECR adapter: local train/eval plus cluster job building and artifact scoring."""

from __future__ import annotations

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
from src.spec.schema import Spec
from .manifest import MANIFEST

ECR_HOME = Path(os.environ.get("ECR_HOME", Path.home() / "ecr"))
ECR_SRC = Path(os.environ.get("ECR_SRC", ECR_HOME / "ECR" / "src_emo"))
ECR_SIF = os.environ.get("ECR_SIF", str(ECR_HOME / "ecr.sif"))
ECR_RUNS = Path(os.environ.get("ECR_RUNS", ECR_HOME / "seedguard_runs"))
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

RANK_DUMP = "rank_dump.jsonl"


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
        with open(log, "w", encoding="utf-8") as handle:
            subprocess.run(
                [os.environ.get("ECR_PYTHON", "python"), "train_rec.py", *FLAGS, *args],
                check=True,
                env=env,
                cwd=ECR_SRC,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )


def load_rank_rows(artifacts: dict) -> list[dict]:
    """Accept uploaded text content or a filesystem path for the rank dump."""
    if RANK_DUMP not in artifacts:
        raise FileNotFoundError(f"missing uploaded artifact {RANK_DUMP!r}")
    raw = artifacts[RANK_DUMP]
    if isinstance(raw, (str, Path)) and Path(str(raw)).is_file():
        text = Path(str(raw)).read_text(encoding="utf-8")
    else:
        text = str(raw)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{RANK_DUMP} is truncated or invalid") from error
    if not rows:
        raise ValueError(f"{RANK_DUMP} is empty")
    return rows


def score_rows(rows: list[dict], names: list[str]) -> dict:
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
        if not subset:
            out[name] = 0.0
            continue
        out[name] = sum(
            METRICS[metric](r["ranks"], [r["label"]], int(k)) for r in subset
        ) / len(subset)
    return out


def _sbatch_wrap(inner: str, log_path: Path) -> list[str]:
    return [
        "--gres=gpu:1",
        "--mem=48G",
        "--time=08:00:00",
        f"--output={log_path}",
        f"--wrap={inner}",
    ]


def _singularity_train_rec(args: list[str]) -> str:
    return " ".join(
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
        with open(ECR_SRC / "save/redial_rec" / RANK_DUMP, encoding="utf-8") as handle:
            return score_rows([json.loads(line) for line in handle], metrics)

    def fingerprint(self) -> dict:
        commit = subprocess.run(
            ["git", "-C", str(ECR_SRC), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return {
            "adapter": "ecr",
            "ecr_commit": commit,
            "sif": ECR_SIF,
            "launcher": LAUNCHER,
        }

    def build_cluster_job(
        self,
        mode: str,
        spec: Spec,
        *,
        train_seed: int | None = None,
        infer_seed: int | None = None,
        checkpoint_path: str | None = None,
        job_id: str | None = None,
    ) -> dict:
        """Build an agent job: sbatch argv + workdir + files to upload."""
        self.manifest.validate_spec(spec)
        hp = spec.hyperparameters

        if mode == "train":
            if train_seed is None:
                raise ValueError("train cluster jobs require train_seed")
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
            return {
                "job_id": job_id or f"ecr-train-{train_seed}",
                "mode": "train",
                "train_seed": train_seed,
                "command": _sbatch_wrap(
                    _singularity_train_rec(args), run / "train.log"
                ),
                "workdir": str(run),
                "upload": [],
            }

        if mode == "evaluate":
            if checkpoint_path is None:
                raise ValueError("evaluate cluster jobs require checkpoint_path")
            if infer_seed is None:
                raise ValueError("evaluate cluster jobs require infer_seed")
            tag = hashlib.sha256(
                f"{checkpoint_path}:{infer_seed}".encode()
            ).hexdigest()[:12]
            run = ECR_RUNS / f"eval_{tag}"
            run.mkdir(parents=True, exist_ok=True)
            dump = ECR_SRC / "save/redial_rec" / RANK_DUMP
            args = [
                "--test",
                "--prompt_encoder",
                checkpoint_path,
                "--output_dir",
                str(run / "tmp"),
                "--seed",
                str(infer_seed),
            ]
            if hp.get("context_mask"):
                args.append("--context_mask")
            # Copy the raw dump into the job workdir for the agent to upload.
            # Scoring and fingerprint stay in the adapter / runner finalize step.
            inner = f"{_singularity_train_rec(args)} && cp {dump} {run / RANK_DUMP}"
            return {
                "job_id": job_id or f"ecr-eval-{tag}",
                "mode": "evaluate",
                "infer_seed": infer_seed,
                "checkpoint_path": checkpoint_path,
                "command": _sbatch_wrap(inner, run / "eval.log"),
                "workdir": str(run),
                "upload": [RANK_DUMP],
            }

        raise ValueError(f"unsupported cluster job mode {mode!r}")

    def _score_uploaded(self, artifacts: dict, metrics: list[str]) -> dict:
        return score_rows(load_rank_rows(artifacts), metrics)


ADAPTER = ECRAdapter
