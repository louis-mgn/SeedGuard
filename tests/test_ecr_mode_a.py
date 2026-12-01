"""Mode A ECR adapter unit tests (no GPU / no real ECR tree)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.adapters.ecr.scoring import load_rank_rows, score_rows
from src.adapters.ecr.workdir import train_config_hash
from src.spec.schema import Spec


def _spec(**overrides):
    payload = {
        "adapter": "ecr",
        "backbone": "ecr",
        "dataset": "redial",
        "hyperparameters": {"max_train_steps": 20},
        "seeds": {"train": [1], "infer": [0], "split": 0},
        "metrics": ["recall@10", "auc"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


class WorkdirTests(unittest.TestCase):
    def test_train_config_hash_stable_for_same_train_fields(self):
        a = _spec()
        b = _spec(seeds={"train": [1, 2, 3], "infer": [0, 9], "split": 0})
        self.assertEqual(train_config_hash(a), train_config_hash(b))

    def test_train_config_hash_changes_with_hyperparameters(self):
        a = _spec(hyperparameters={"max_train_steps": 20})
        b = _spec(hyperparameters={"max_train_steps": 21})
        self.assertNotEqual(train_config_hash(a), train_config_hash(b))


class ScoringTests(unittest.TestCase):
    def test_load_rank_rows_filters_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rank_dump.jsonl"
            rows = [
                {"phase": 0, "ranks": [1, 2], "label": 1, "sent": 1, "score": 0.9},
                {"phase": 1, "ranks": [3, 1, 2], "label": 1, "sent": 1, "score": 0.8},
                {"phase": 1, "ranks": [2, 3, 1], "label": 2, "sent": 0, "score": 0.1},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            loaded = load_rank_rows(path, phase=1)
            self.assertEqual(len(loaded), 2)
            metrics = score_rows(loaded, ["recall@1", "auc"])
            self.assertIn("recall@1", metrics)
            self.assertIn("auc", metrics)

    def test_missing_dump_mentions_patch7(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_rank_rows(Path("/no/such/rank_dump.jsonl"))
        self.assertIn("Patch 7", str(ctx.exception))


class ExecutorModeATests(unittest.TestCase):
    def test_default_launcher_is_local(self):
        from src.adapters.ecr import executor as ex

        self.assertEqual(ex.LAUNCHER, "local")

    def test_train_uses_workdir_and_run_ecr(self):
        from src.adapters.ecr.executor import ECRAdapter

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            # Minimal layout so prepare_workdir is bypassed via mock.
            ckpt_dir = work / "save" / "train2026" / "best"
            ckpt_dir.mkdir(parents=True)
            model = ckpt_dir / "model.pt"
            model.write_bytes(b"fake-weights")

            calls: list[tuple] = []

            def fake_run(args, log, *, cwd, env_extra=None):
                calls.append((list(args), Path(cwd), dict(env_extra or {})))

            with (
                patch("src.adapters.ecr.executor.job_workdir", return_value=work),
                patch("src.adapters.ecr.executor.prepare_workdir", return_value=work),
                patch("src.adapters.ecr.executor.run_ecr", side_effect=fake_run),
            ):
                result = ECRAdapter()._train({}, _spec(), 1, 0, None)

            self.assertEqual(result.checkpoint_path, str(ckpt_dir))
            self.assertTrue(result.checkpoint_hash.endswith("_best"))
            self.assertEqual(len(calls), 1)
            args, cwd, env = calls[0]
            self.assertEqual(cwd, work)
            self.assertIn("--max_train_steps", args)
            self.assertIn("20", args)
            self.assertIn("ECR_RANK_DUMP", env)

    def test_evaluate_reads_dump_after_run(self):
        from src.adapters.base import TrainResult
        from src.adapters.ecr.executor import ECRAdapter

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            ckpt = work / "save" / "trainX" / "best"
            ckpt.mkdir(parents=True)
            dump = work / "save" / "redial_rec" / "rank_dump.jsonl"
            dump.parent.mkdir(parents=True)
            (work / "train_rec.py").touch()

            # Layout: checkpoint_path.parents[2] == work
            self.assertEqual(ckpt.parents[2], work)

            def fake_run(args, log, *, cwd, env_extra=None):
                dump.write_text(
                    json.dumps(
                        {
                            "phase": 1,
                            "ranks": [7, 8, 9],
                            "label": 7,
                            "sent": 1,
                            "score": 0.9,
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "phase": 1,
                            "ranks": [1, 2, 3],
                            "label": 9,
                            "sent": 0,
                            "score": 0.1,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            # Ensure the recovered workdir is detected as a private job dir.
            (work / "save" / "redial_rec").mkdir(parents=True, exist_ok=True)
            trained = TrainResult(str(ckpt), "abc_best", "redial", 0, _spec())
            with patch("src.adapters.ecr.executor.run_ecr", side_effect=fake_run):
                metrics = ECRAdapter()._evaluate(trained, 0, ["recall@1", "auc"])
            self.assertIn("recall@1", metrics)
            # Row1 hits@1, row2 misses@1 → mean 0.5
            self.assertEqual(metrics["recall@1"], 0.5)
            self.assertIn("auc", metrics)


if __name__ == "__main__":
    unittest.main()
