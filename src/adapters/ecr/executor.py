import glob
import hashlib
import json
import os
import shlex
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
PUBLISHED = "published"

FLAGS = """
--dataset redial_gen --n_prefix_rec 10
--per_device_train_batch_size 16 --gradient_accumulation_steps 8
--per_device_eval_batch_size 32 --context_max_length 200 --prompt_max_length 200
--entity_max_length 32 --num_warmup_steps 530 --learning_rate 1e-4
--like_score 2.0 --dislike_score 1.0 --notsay_score 0.5
--weighted_loss --nei_mer --use_sentiment
""".split()

METRICS = {
    "recall": compute_recall,
    "recall_true": compute_recall,
    "ndcg": compute_ndcg,
    "mrr": compute_mrr,
}


def flatten(opts):
    return [str(x) for pair in opts.items() for x in pair]


def workdir(run):
    run.mkdir(parents=True, exist_ok=True)
    for item in ECR_SRC.iterdir():
        link = run / item.name
        if item.name != "save" and not link.exists():
            link.symlink_to(item)
    (run / "save/redial_rec").mkdir(parents=True, exist_ok=True)
    return run


def run_ecr(args, run, log):
    env = {
        **os.environ,
        "WANDB_MODE": "offline",
        "SINGULARITYENV_WANDB_MODE": "offline",
        "SINGULARITYENV_PYTHONNOUSERSITE": "1",
    }
    if LAUNCHER == "slurm":
        inner = shlex.join(
            [
                "singularity",
                "exec",
                "--nv",
                "--pwd",
                str(run),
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
                cwd=run,
                stdout=f,
                stderr=subprocess.STDOUT,
            )


def find_model(run):
    for stage in ("best", "final"):
        found = sorted(glob.glob(f"{run}/ckpt*/{stage}/model.pt"))
        if found:
            return Path(found[-1])
    raise FileNotFoundError(f"no model.pt under {run}")


def hashed(model, spec, split_seed):
    digest = hashlib.sha256(model.read_bytes()).hexdigest()[:16]
    return TrainResult(str(model.parent), digest, "redial", split_seed, spec)


def spec_id(spec):
    config = json.dumps(spec.model_dump(exclude={"seeds", "metrics"}), sort_keys=True)
    return hashlib.sha256(config.encode()).hexdigest()[:8]


def score(rows, names):
    if not rows:
        raise ValueError("empty rank dump")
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
        run = workdir(ECR_RUNS / f"{spec_id(spec)}_seed{train_seed}")
        args = flatten(
            {
                "--prompt_encoder": "data/saved/pre/",
                "--output_dir": run / "ckpt",
                "--seed": train_seed,
                "--num_train_epochs": int(hp.get("num_train_epochs", 5)),
            }
        )
        if "max_train_steps" in hp:
            args += ["--max_train_steps", str(int(hp["max_train_steps"]))]
        run_ecr(args, run, run / "train.log")
        return hashed(find_model(run), spec, split_seed)

    def load(self, spec, checkpoint):
        model = (
            ECR_SRC / "data/saved/rec/model.pt"
            if checkpoint == PUBLISHED
            else find_model(ECR_RUNS / checkpoint)
        )
        if not model.is_file():
            raise FileNotFoundError(f"no checkpoint {checkpoint!r} at {model}")
        return hashed(model, spec, spec.seeds.split)

    def _evaluate(self, result, infer_seed, metrics):
        mask = bool(result.spec.hyperparameters.get("context_mask"))
        tag = f"{result.checkpoint_hash}_{infer_seed}{'_masked' if mask else ''}"
        run = workdir(ECR_RUNS / f"eval_{tag}")
        args = ["--test"] + flatten(
            {
                "--prompt_encoder": result.checkpoint_path,
                "--output_dir": run / "tmp",
                "--seed": infer_seed,
            }
        )
        if mask:
            args.append("--context_mask")
        run_ecr(args, run, run / "eval.log")
        with open(run / "save/redial_rec/rank_dump.jsonl") as f:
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
