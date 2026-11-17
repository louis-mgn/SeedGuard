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
    def setUp(self):
        self.out_dir = tempfile.mkdtemp()

    def test_train_mode_rejects_checkpoints(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "checkpoints": ["abc.npy"]})

    def test_evaluate_mode_needs_a_checkpoint(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "mode": "evaluate", "seeds": {"infer": [1]}})

    def test_evaluate_mode_rejects_train_seeds(self):
        with self.assertRaises(ValidationError):
            Spec.model_validate({**BASE, "mode": "evaluate", "checkpoints": ["a.npy"]})

    def test_from_text(self):
        spec = Spec.from_text(
            "adapter: dummy\nbackbone: linear\ndataset: synthetic\n"
            "seeds: {train: [1], infer: [1]}\nmetrics: [mse]\n"
        )
        self.assertEqual(spec.mode, "train")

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
        summary = run_local_experiment(adapter, spec, self.out_dir)
        self.assertEqual(list(summary["jobs"]), names)
        for name, job in summary["jobs"].items():
            self.assertEqual(job["status"], "completed", job.get("error"))
            self.assertEqual(job["checkpoint"], name)
            self.assertIsNone(job["train_seed"])
            self.assertEqual(job["learning_curve"], [])

        scores = {score_job(j, "mse") for j in summary["jobs"].values()}
        self.assertEqual(len(scores), 2)

    def test_single_checkpoint_has_no_variance(self):
        adapter = DummyAdapter()
        trained = adapter.train(Spec.model_validate(BASE), 3, 0)
        spec = Spec.model_validate(
            {
                **BASE,
                "mode": "evaluate",
                "checkpoints": [f"{trained.checkpoint_hash}.npy"],
                "seeds": {"infer": [1, 2, 3]},
            }
        )
        summary = run_local_experiment(adapter, spec, self.out_dir)
        self.assertEqual(len(summary["jobs"]), 1)


class EcrLoadTests(unittest.TestCase):
    def setUp(self):
        from src.adapters.ecr import executor

        tmp = Path(tempfile.mkdtemp())
        (tmp / "src_emo/data/saved/rec").mkdir(parents=True)
        (tmp / "src_emo/data/saved/rec/model.pt").write_bytes(b"published")
        best = tmp / "runs/seed1_915283/ckpt20261117/best"
        best.mkdir(parents=True)
        (best / "model.pt").write_bytes(b"seed1")
        (tmp / "runs/seed9_empty").mkdir(parents=True)

        executor.ECR_SRC = tmp / "src_emo"
        executor.ECR_RUNS = tmp / "runs"
        self.adapter = executor.ECRAdapter()
        self.spec = Spec.model_validate(
            {
                "adapter": "ecr",
                "backbone": "ecr",
                "dataset": "redial",
                "mode": "evaluate",
                "checkpoints": ["seed1_915283", "published"],
                "seeds": {"infer": [8]},
                "metrics": ["ndcg@10"],
            }
        )

    def test_loads_a_run_dir_and_the_published_model(self):
        trained = self.adapter.load(self.spec, "seed1_915283")
        published = self.adapter.load(self.spec, "published")
        self.assertTrue(trained.checkpoint_path.endswith("best"))
        self.assertTrue(published.checkpoint_path.endswith("rec"))
        self.assertNotEqual(trained.checkpoint_hash, published.checkpoint_hash)
        self.assertEqual(trained.split_seed, self.spec.seeds.split)

    def test_hash_identifies_the_weights(self):
        twice = {
            self.adapter.load(self.spec, "published").checkpoint_hash for _ in range(2)
        }
        self.assertEqual(len(twice), 1)

    def test_missing_checkpoint_is_named(self):
        for bad in ("seed9_empty", "nope"):
            with self.assertRaises(FileNotFoundError):
                self.adapter.load(self.spec, bad)


if __name__ == "__main__":
    unittest.main()
