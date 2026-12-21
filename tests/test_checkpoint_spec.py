import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from src.adapters.dummy.executor import DummyAdapter
from src.scheduler.backends.local import run_local_experiment, score_job
from src.spec import checkpoints
from src.spec.schema import Spec

BASE = {
    "adapter": "dummy",
    "backbone": "linear",
    "dataset": "synthetic",
    "hyperparameters": {"epochs": 5},
    "seeds": {"train": [1], "infer": [1, 2]},
    "metrics": ["mse"],
}


class CheckpointSpecTests(unittest.TestCase):
    def test_train_mode_rejects_checkpoints(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "checkpoints": ["abc.npy"]})

    def test_evaluate_mode_needs_a_checkpoint(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "mode": "evaluate", "seeds": {"infer": [1]}})

    def test_evaluate_mode_rejects_train_seeds(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "mode": "evaluate", "checkpoints": ["a.npy"]})

    def test_checkpoint_name_is_a_safe_training_only_slug(self):
        named = Spec.model_validate({**BASE, "checkpoint_name": "sentiment_v2"})
        self.assertEqual(named.checkpoint_name, "sentiment_v2")
        for invalid_name in ("../escape", "has spaces", ""):
            with self.subTest(invalid_name=invalid_name):
                with self.assertRaises(ValidationError):
                    Spec.model_validate({**BASE, "checkpoint_name": invalid_name})
        with self.assertRaises(ValidationError):
            Spec.model_validate(
                {
                    **BASE,
                    "mode": "evaluate",
                    "checkpoints": ["a.npy"],
                    "checkpoint_name": "sentiment",
                    "seeds": {"infer": [1]},
                }
            )

    def test_named_dummy_checkpoint_includes_its_training_seed(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch(
                "src.adapters.dummy.executor.ARTIFACT_DIR",
                Path(temporary_directory),
            ):
                spec = Spec.model_validate({**BASE, "checkpoint_name": "sentiment"})
                trained = DummyAdapter().train(spec, 7, 0)
                self.assertEqual(
                    Path(trained.checkpoint_path).name,
                    "checkpoint_sentiment_7.npy",
                )
                loaded = DummyAdapter().load(spec, "checkpoint_sentiment_7.npy")
                self.assertEqual(loaded.checkpoint_hash, trained.checkpoint_hash)

    def test_evaluate_spans_the_checkpoints_as_a_train_axis(self):
        adapter = DummyAdapter()
        names = []
        for seed in (1, 2):
            trained = adapter.train(Spec.model_validate(BASE), seed, 0)
            names.append(f"{trained.checkpoint_hash}.npy")
        for name in names:
            self.assertIn(name, checkpoints.available("dummy"))

        spec = Spec.model_validate(
            {
                **BASE,
                "mode": "evaluate",
                "checkpoints": names,
                "seeds": {"infer": [1, 2]},
            }
        )
        summary = run_local_experiment(adapter, spec)
        self.assertEqual(list(summary["jobs"]), names)
        for name, job in summary["jobs"].items():
            self.assertEqual(job["status"], "completed", job.get("error"))
            self.assertEqual(job["checkpoint"], name)
            self.assertIsNone(job["train_seed"])
            self.assertEqual(job["learning_curve"], [])

        scores = {score_job(j, "mse") for j in summary["jobs"].values()}
        self.assertEqual(len(scores), 2)


class EcrLoadTests(unittest.TestCase):
    def setUp(self):
        from src.adapters.ecr import executor

        tmp = Path(tempfile.mkdtemp())
        best = tmp / "runs/seed1_915283/save/train20261117/best"
        best.mkdir(parents=True)
        (best / "model.pt").write_bytes(b"seed1-weights")
        (tmp / "runs/seed9_empty/save").mkdir(parents=True)

        executor.ECR_RUNS = tmp / "runs"
        self.adapter = executor.ECRAdapter()
        self.spec = Spec.model_validate(
            {
                "adapter": "ecr",
                "backbone": "ecr",
                "dataset": "redial",
                "mode": "evaluate",
                "checkpoints": ["seed1_915283"],
                "seeds": {"infer": [8]},
                "metrics": ["ndcg@10"],
            }
        )

    def test_loads_a_run_dir(self):
        result = self.adapter.load(self.spec, "seed1_915283")
        self.assertTrue(result.checkpoint_path.endswith("best"))
        self.assertEqual(result.split_seed, self.spec.seeds.split)
        self.assertTrue(result.checkpoint_hash.endswith("_best"))

    def test_hash_identifies_the_weights(self):
        twice = {
            self.adapter.load(self.spec, "seed1_915283").checkpoint_hash
            for _ in range(2)
        }
        self.assertEqual(len(twice), 1)

    def test_missing_checkpoint_is_named(self):
        for bad in ("seed9_empty", "nope"):
            with self.assertRaises(FileNotFoundError):
                self.adapter.load(self.spec, bad)


if __name__ == "__main__":
    unittest.main()
