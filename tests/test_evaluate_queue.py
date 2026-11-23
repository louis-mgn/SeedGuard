import json
import tempfile
import unittest
from pathlib import Path

import yaml

from runner.run import main
from src.adapters.dummy.executor import DummyAdapter
from src.scheduler.decide import decide
from src.spec.schema import Spec

TRAIN = {
    "adapter": "dummy",
    "backbone": "linear",
    "dataset": "synthetic",
    "hyperparameters": {"epochs": 5},
    "seeds": {"train": [1], "infer": [1, 2]},
    "metrics": ["mse"],
}


class EvaluateQueueTests(unittest.TestCase):
    def setUp(self):
        adapter = DummyAdapter()
        self.names = [
            f"{adapter.train(Spec.model_validate(TRAIN), seed, 0).checkpoint_hash}.npy"
            for seed in (1, 2)
        ]
        self.spec = {
            **TRAIN,
            "mode": "evaluate",
            "checkpoints": self.names,
            "seeds": {"infer": [1, 2]},
        }
        self.tmp = Path(tempfile.mkdtemp())
        self.spec_path = self.tmp / "spec.yaml"
        self.spec_path.write_text(yaml.safe_dump(self.spec), encoding="utf-8")

    def test_decide_plans_one_job_per_checkpoint(self):
        plan = decide(Spec.model_validate(self.spec), None, {})
        self.assertEqual(plan["action"], "run")
        self.assertEqual(plan["seeds"], [0, 1])

    def test_runner_resolves_the_index_to_a_checkpoint(self):
        out = self.tmp / "job.json"
        code = main([str(self.spec_path), "--train-seed", "1", "--out", str(out)])
        job = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(code, 0, job.get("error"))
        self.assertEqual(job["checkpoint"], self.names[1])
        self.assertIsNone(job["train_seed"])
        self.assertEqual(sorted(job["metrics"]), ["1", "2"])

    def test_each_index_gives_a_different_checkpoint(self):
        hashes = []
        for index in (0, 1):
            out = self.tmp / f"job{index}.json"
            main([str(self.spec_path), "--train-seed", str(index), "--out", str(out)])
            hashes.append(
                json.loads(out.read_text(encoding="utf-8"))["checkpoint_hash"]
            )
        self.assertEqual(len(set(hashes)), 2)


if __name__ == "__main__":
    unittest.main()
