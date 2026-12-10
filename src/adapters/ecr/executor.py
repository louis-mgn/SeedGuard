"""ECR adapter — Mode A.

Who calls this
--------------
``python -m runner.run`` already runs *inside* a Singularity container on a
GPU node. This adapter therefore only starts ``train_rec.py`` as a normal
subprocess (``ECR_LAUNCHER=local``). It must not call ``sbatch`` itself.

Mode B (legacy)
---------------
The older design where the adapter submitted Slurm jobs lives in
``executor_mode_b_legacy.py``. Set ``ECR_LAUNCHER=slurm`` only if you
intentionally want that behaviour on a login node (not for the agent).

Private workdirs
----------------
Each train seed gets its own cwd under ``ECR_RUNS`` (see ``workdir.py``) so
concurrent jobs do not race on shared ``save/redial_rec/``. Ranking dumps
come from Patch 7 via ``ECR_RANK_DUMP`` / ``scoring.py``.
"""

from __future__ import annotations

import glob
import hashlib
import os
import subprocess
from pathlib import Path

from src.adapters.base import Adapter, TrainResult
from src.adapters.ecr.manifest import MANIFEST
from src.adapters.ecr.scoring import load_rank_rows, score_rows
from src.adapters.ecr.workdir import ECR_RUNS, ECR_SRC, job_workdir, prepare_workdir

ECR_SIF = os.environ.get("ECR_SIF", str(Path.home() / "ecr/ecr.sif"))
# Mode A default. Use ECR_LAUNCHER=slurm only for legacy Mode B.
LAUNCHER = os.environ.get("ECR_LAUNCHER", "local")
ECR_PYTHON = os.environ.get("ECR_PYTHON", "python")

# Fixed ECR CLI flags shared by train and eval (dataset / batch / lengths).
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


def run_ecr(
    args: list[str], log: Path, *, cwd: Path, env_extra: dict | None = None
) -> None:
    """Run one ECR ``train_rec.py`` invocation.

    Mode A (default): plain subprocess in ``cwd`` (already inside the container).
    Mode B (``ECR_LAUNCHER=slurm``): ``sbatch --wait`` wrapping singularity — legacy only.
    """
    env = {
        **os.environ,
        "WANDB_MODE": "offline",
        "SINGULARITYENV_WANDB_MODE": "offline",
        "SINGULARITYENV_PYTHONNOUSERSITE": "1",
        **(env_extra or {}),
    }
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)

    if LAUNCHER == "slurm":
        # Legacy Mode B — only works on a login node, not inside the container.
        inner = " ".join(
            [
                "singularity",
                "exec",
                "--nv",
                "--pwd",
                str(cwd),
                ECR_SIF,
                ECR_PYTHON,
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
        return

    try:
        with open(log, "w", encoding="utf-8") as handle:
            subprocess.run(
                [ECR_PYTHON, "train_rec.py", *FLAGS, *args],
                check=True,
                env=env,
                cwd=cwd,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
    except subprocess.CalledProcessError as error:
        tail = ""
        if log.is_file():
            tail = "\n".join(
                log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            )
        raise RuntimeError(
            f"ECR exited with {error.returncode}; log {log}:\n{tail}"
        ) from error


def _git(*args: str) -> str | None:
    """Best-effort git probe of the ECR source tree (for fingerprints)."""
    try:
        proc = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={ECR_SRC}",
                "-C",
                str(ECR_SRC),
                *args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _find_checkpoint(output_root: Path) -> tuple[str, str]:
    """Return ``(checkpoint_dir, short_hash_tag)`` for the newest best/final model."""
    best = sorted(glob.glob(str(output_root / "train*" / "best" / "model.pt")))
    final = sorted(glob.glob(str(output_root / "train*" / "final" / "model.pt")))
    # Also accept older ckpt*/ layout from the legacy executor.
    if not best and not final:
        best = sorted(glob.glob(str(output_root / "ckpt*" / "best" / "model.pt")))
        final = sorted(glob.glob(str(output_root / "ckpt*" / "final" / "model.pt")))
    chosen = best or final
    if not chosen:
        raise FileNotFoundError(
            f"No checkpoint under {output_root} (looked for train*/best|final and ckpt*/best|final)"
        )
    path = chosen[-1]
    which = "best" if path in best else "final"
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    # Use "_" not ":" — hashes appear in folder names on Windows too.
    return os.path.dirname(path), f"{digest}_{which}"


class ECRAdapter(Adapter):
    """Train / evaluate one ECR seed using Mode A (in-container subprocess)."""

    manifest = MANIFEST

    def _train(self, lib_cfg, spec, train_seed, split_seed, on_epoch):
        # split_seed useless no ?? should be removed 
        # on_epoch is unused: train_rec.py does not call into SeedGuard callbacks.
        work = job_workdir(spec, train_seed)
        prepare_workdir(work)
        dump = work / "save" / "redial_rec" / "rank_dump.jsonl"
        output_dir = work / "save" / "train"
        hp = spec.hyperparameters
        args = [
            "--prompt_encoder",
            "data/saved/pre/",
            "--output_dir",
            str(output_dir),
            "--seed",
            str(train_seed),
            "--num_train_epochs",
            str(int(hp.get("num_train_epochs", 5))),
        ]
        if "max_train_steps" in hp:
            args += ["--max_train_steps", str(int(hp["max_train_steps"]))]

        run_ecr(
            args,
            work / "train.log",
            cwd=work,
            env_extra={"ECR_RANK_DUMP": str(dump)},
        )
        ckpt_dir, ckpt_hash = _find_checkpoint(work / "save")
        return TrainResult(ckpt_dir, ckpt_hash, "redial", split_seed, spec)

    def load(self, spec, checkpoint):
        # expects checkpoint to be the folder name under ECR_RUNS and not the hash !
        ckpt_dir, ckpt_hash = _find_checkpoint(ECR_RUNS / checkpoint / "save")
        return TrainResult(ckpt_dir, ckpt_hash, "redial", spec.seeds.split, spec)

    def _evaluate(self, result, infer_seed, metrics):
        # Recover the private workdir: .../save/trainSTAMP/best -> parents[2] == work
        work = Path(result.checkpoint_path).resolve().parents[2]
        if not (work / "save" / "redial_rec").is_dir() and not (work / "data").exists():
            # Fallback if layout differs: rebuild a workdir tagged by checkpoint hash.
            safe_hash = str(result.checkpoint_hash).replace(":", "_")
            work = ECR_RUNS / f"eval_{safe_hash}"
            prepare_workdir(work)
        elif not (work / "train_rec.py").exists():
            prepare_workdir(work)

        dump = Path(
            os.environ.get(
                "ECR_RANK_DUMP", work / "save" / "redial_rec" / "rank_dump.jsonl"
            )
        )
        if dump.exists():
            dump.unlink()

        args = [
            "--test",
            "--prompt_encoder",
            result.checkpoint_path,
            "--output_dir",
            str(work / "save" / "eval_tmp"),
            "--seed",
            str(infer_seed),
        ]
        if result.spec.hyperparameters.get("context_mask"):
            args.append("--context_mask")

        run_ecr(
            args,
            work / f"eval_{infer_seed}.log",
            cwd=work,
            env_extra={"ECR_RANK_DUMP": str(dump)},
        )
        rows = load_rank_rows(dump, phase=1)
        return score_rows(rows, metrics)

    def fingerprint(self):
        """Provenance blob stored on every job result (commit, image, launcher)."""
        status = _git("status", "--porcelain")
        return {
            "adapter": "ecr",
            "ecr_commit": _git("rev-parse", "HEAD"),
            "ecr_dirty": None if status is None else bool(status),
            "sif": ECR_SIF,
            "sif_sha256": os.environ.get("ECR_SIF_SHA256"),
            "launcher": LAUNCHER,
            "ecr_src": str(ECR_SRC),
        }


ADAPTER = ECRAdapter
