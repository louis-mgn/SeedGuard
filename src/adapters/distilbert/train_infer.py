"""Train and evaluate DistilBERT on SST-2 through a small JSON CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

MODEL_BY_BACKBONE = {"distilbert": "distilbert-base-uncased"}
DATASET = ("nyu-mll/glue", "sst2")
VALID_METRICS = {"accuracy", "precision", "recall", "roc_auc", "f1"}


def _read_spec(path: Path) -> dict[str, Any]:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read experiment spec {path}: {error}") from error
    if not isinstance(spec, dict):
        raise ValueError("Experiment spec must be a JSON object")
    if spec.get("backbone") not in MODEL_BY_BACKBONE:
        raise ValueError(f"Unsupported backbone: {spec.get('backbone')!r}")
    if str(spec.get("dataset", "")).lower() != "sst2":
        raise ValueError("This project currently supports dataset='sst2' only")
    if not isinstance(spec.get("hyperparameters", {}), dict):
        raise ValueError("Spec hyperparameters must be an object")
    return spec


def _hp(spec: dict[str, Any], name: str, default: Any) -> Any:
    return spec.get("hyperparameters", {}).get(name, default)


def _validate_hyperparameters(spec: dict[str, Any]) -> None:
    positive = {
        "epochs": 2,
        "train_batch_size": 32,
        "eval_batch_size": 64,
        "max_length": 64,
        "n_train": 5000,
        "n_eval": 872,
    }
    for name, default in positive.items():
        value = _hp(spec, name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be a positive number")
    if _hp(spec, "max_length", 64) > 512:
        raise ValueError("max_length cannot exceed DistilBERT's 512-token limit")

    learning_rate = _hp(spec, "learning_rate", 2e-5)
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a positive number")

    mc_dropout = _hp(spec, "mc_dropout", True)
    if not isinstance(mc_dropout, bool):
        raise ValueError("mc_dropout must be true or false")
    mc_passes = _hp(spec, "mc_passes", 10)
    if isinstance(mc_passes, bool) or not isinstance(mc_passes, int) or mc_passes < 1:
        raise ValueError("mc_passes must be a positive integer")


def _tokenize(dataset, tokenizer, max_length: int):
    def encode(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset.map(encode, batched=True)
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"],
    )
    return tokenized


def _training_data(spec: dict[str, Any], tokenizer, split_seed: int):
    from datasets import load_dataset

    _validate_hyperparameters(spec)
    dataset = load_dataset(*DATASET)
    n_train = int(_hp(spec, "n_train", 5000))
    n_eval = int(_hp(spec, "n_eval", 872))
    train_raw = dataset["train"].shuffle(seed=split_seed)
    train_raw = train_raw.select(range(min(n_train, len(train_raw))))
    validation_raw = dataset["validation"].select(
        range(min(n_eval, len(dataset["validation"])))
    )

    split_digest = hashlib.sha256()
    split_digest.update(
        json.dumps(
            {
                "dataset": "sst2",
                "split_seed": split_seed,
                "n_train": len(train_raw),
                "n_eval": len(validation_raw),
            },
            sort_keys=True,
        ).encode()
    )
    for row in train_raw:
        split_digest.update(
            json.dumps([row["sentence"], row["label"]], ensure_ascii=False).encode()
        )
    for row in validation_raw:
        split_digest.update(
            json.dumps([row["sentence"], row["label"]], ensure_ascii=False).encode()
        )

    max_length = int(_hp(spec, "max_length", 64))
    return (
        _tokenize(train_raw, tokenizer, max_length),
        _tokenize(validation_raw, tokenizer, max_length),
        split_digest.hexdigest(),
    )


def _validation_data(spec: dict[str, Any], tokenizer):
    from datasets import load_dataset

    _validate_hyperparameters(spec)
    dataset = load_dataset(*DATASET)
    n_eval = int(_hp(spec, "n_eval", 872))
    validation = dataset["validation"].select(
        range(min(n_eval, len(dataset["validation"])))
    )
    return _tokenize(
        validation,
        tokenizer,
        int(_hp(spec, "max_length", 64)),
    )


<<<<<<< HEAD
def _metric_values(labels, predictions, positive_probabilities) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        roc_auc_score,
        f1_score,
    )

    # maybe not needed, but just in case
    unique_labels = set(labels)
    if unique_labels != {0, 1}:
        raise ValueError(
            f"ROC-AUC requires both sentiment classes (0 and 1); "
            f"found labels: {sorted(unique_labels)}"
        )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(labels, positive_probabilities)),
=======
def _metric_values(labels, predictions, positive_probabilities, include_roc_auc=True) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score

    #maybe not needed, but just in case
    unique_labels = set(labels)                                                             
    if unique_labels != {0, 1} and include_roc_auc:                                                             
        raise ValueError(                                                                   
             f"ROC-AUC requires both sentiment classes (0 and 1); "                          
             f"found labels: {sorted(unique_labels)}"                                        
        ) 
    values = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
>>>>>>> b5c0882 (fix: changes to requested metrics)
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
    }
    if include_roc_auc:
        values["roc_auc"] = float(roc_auc_score(labels, positive_probabilities))
    return values
       


def _checkpoint_hash(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def train(
    spec_path: Path,
    train_seed: int,
    split_seed: int,
    checkpoint_root: Path,
) -> dict[str, Any]:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    spec = _read_spec(spec_path)
    _validate_hyperparameters(spec)
    if spec.get("mode", "train") != "train":
        raise ValueError("train command requires a spec with mode='train'")

    model_name = MODEL_BY_BACKBONE[spec["backbone"]]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_dataset, validation_dataset, split_hash = _training_data(
        spec, tokenizer, split_seed
    )

    set_seed(train_seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    )
    history: list[dict[str, float]] = []

    class EvaluationHistory(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            row = {"epoch": float(state.epoch or len(history) + 1)}
            row.update(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
            )
            history.append(row)

    def compute_metrics(prediction) -> dict[str, float]:
        import numpy as np

        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]

        logits = np.asarray(logits)
        predictions = logits.argmax(axis=-1)
        shifted_logits = logits - logits.max(axis=-1, keepdims=True)
        probabilities = np.exp(shifted_logits)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        return _metric_values(prediction.label_ids, predictions, probabilities[:, 1], include_roc_auc="roc_auc" in spec["metrics"])

    checkpoint_root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".train-seed{train_seed}-", dir=checkpoint_root)
    )
    try:
        args = TrainingArguments(
            output_dir=str(temporary_root / "trainer"),
            num_train_epochs=float(_hp(spec, "epochs", 2)),
            per_device_train_batch_size=int(_hp(spec, "train_batch_size", 32)),
            per_device_eval_batch_size=int(_hp(spec, "eval_batch_size", 64)),
            learning_rate=float(_hp(spec, "learning_rate", 2e-5)),
            seed=train_seed,
            data_seed=train_seed,
            eval_strategy="epoch",
            save_strategy="no",
            logging_strategy="epoch",
            report_to=[],
            disable_tqdm=True,
            dataloader_num_workers=0,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EvaluationHistory()],
        )
        train_output = trainer.train()
        model_dir = temporary_root / "model"
        trainer.save_model(str(model_dir))
        tokenizer.save_pretrained(model_dir)

        checkpoint_hash = _checkpoint_hash(model_dir)
        checkpoint_path = checkpoint_root / checkpoint_hash
        metadata = {
            "checkpoint_hash": checkpoint_hash,
            "split_hash": split_hash,
            "train_seed": train_seed,
            "split_seed": split_seed,
            "train_loss": float(train_output.training_loss),
        }
        _write_json(model_dir / "seedguard.json", metadata)

        if checkpoint_path.exists():
            shutil.rmtree(temporary_root)
        else:
            os.replace(model_dir, checkpoint_path)
            shutil.rmtree(temporary_root)

        return {
            "checkpoint_path": str(checkpoint_path.resolve()),
            "checkpoint_hash": checkpoint_hash,
            "split_hash": split_hash,
            "learning_curve": history,
            "stopped_early": False,
        }
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


def infer(
    spec_path: Path,
    checkpoint: Path,
    infer_seed: int,
    metrics: list[str],
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    spec = _read_spec(spec_path)
    _validate_hyperparameters(spec)
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    if not metrics or any(metric not in VALID_METRICS for metric in metrics):
        raise ValueError(f"Unsupported metrics: {metrics}")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    validation_data = _validation_data(spec, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    mc_dropout = bool(_hp(spec, "mc_dropout", True))
    mc_passes = int(_hp(spec, "mc_passes", 10)) if mc_dropout else 1
    if mc_dropout:
        dropout_types = (
            torch.nn.Dropout,
            torch.nn.Dropout1d,
            torch.nn.Dropout2d,
            torch.nn.Dropout3d,
            torch.nn.AlphaDropout,
            torch.nn.FeatureAlphaDropout,
        )
        for module in model.modules():
            if isinstance(module, dropout_types):
                module.train()

    # Set the inference random stream after model construction/loading.
    set_seed(infer_seed)
    loader = DataLoader(
        validation_data,
        batch_size=int(_hp(spec, "eval_batch_size", 64)),
        shuffle=False,
    )

    probability_sum = None
    labels = None
    with torch.inference_mode():
        for pass_index in range(mc_passes):
            pass_probabilities = []
            pass_labels = []
            for batch in loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                pass_probabilities.append(logits.softmax(dim=-1).cpu())
                if pass_index == 0:
                    pass_labels.append(batch["label"].cpu())
            current_probabilities = torch.cat(pass_probabilities)
            probability_sum = (
                current_probabilities
                if probability_sum is None
                else probability_sum + current_probabilities
            )
            if pass_index == 0:
                labels = torch.cat(pass_labels).numpy()

    mean_probabilities = (probability_sum / mc_passes).numpy()
    predictions = mean_probabilities.argmax(axis=-1)
    all_metrics = _metric_values(labels, predictions, mean_probabilities[:, 1], include_roc_auc="roc_auc" in metrics)
    return {
        "metrics": {metric: all_metrics[metric] for metric in metrics},
        "infer_seed": infer_seed,
        "mc_dropout": mc_dropout,
        "mc_passes": mc_passes,
        "n_examples": len(labels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train")
    train_parser.add_argument("--spec", type=Path, required=True)
    train_parser.add_argument("--train-seed", type=int, required=True)
    train_parser.add_argument("--split-seed", type=int, required=True)
    train_parser.add_argument("--checkpoint-root", type=Path, required=True)
    train_parser.add_argument("--result", type=Path, required=True)

    infer_parser = commands.add_parser("infer")
    infer_parser.add_argument("--spec", type=Path, required=True)
    infer_parser.add_argument("--checkpoint", type=Path, required=True)
    infer_parser.add_argument("--infer-seed", type=int, required=True)
    infer_parser.add_argument("--metrics", required=True)
    infer_parser.add_argument("--result", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "train":
        result = train(
            args.spec,
            args.train_seed,
            args.split_seed,
            args.checkpoint_root,
        )
    else:
        try:
            metrics = json.loads(args.metrics)
        except json.JSONDecodeError as error:
            raise ValueError("--metrics must be a JSON array") from error
        if not isinstance(metrics, list) or not all(
            isinstance(metric, str) for metric in metrics
        ):
            raise ValueError("--metrics must be a JSON array of strings")
        result = infer(
            args.spec,
            args.checkpoint,
            args.infer_seed,
            metrics,
        )

    _write_json(args.result, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
