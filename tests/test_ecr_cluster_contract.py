"""ECR adapter owns cluster commands, scoring, and fingerprint for the agent path."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from runner.run import build_cluster_jobs, finalize_cluster_result
from src.adapters.ecr.executor import ECRAdapter, RANK_DUMP
from src.spec.schema import Spec


def make_spec(**overrides):
    payload = {
        "adapter": "ecr",
        "backbone": "ecr",
        "dataset": "redial",
        "hyperparameters": {"num_train_epochs": 1},
        "seeds": {"train": [1], "infer": [0, 1]},
        "metrics": ["recall@1", "ndcg@10", "auc"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


def sample_dump() -> str:
    rows = [
        {"ranks": [10, 20, 30], "label": 10, "sent": 1, "score": 0.9},
        {"ranks": [1, 2, 3], "label": 99, "sent": 0, "score": 0.1},
        {"ranks": [5, 10, 15], "label": 5, "sent": 1, "score": 0.8},
    ]
    return "\n".join(json.dumps(row) for row in rows) + "\n"


class ECRClusterContractTests(unittest.TestCase):
    def setUp(self):
        self.adapter = ECRAdapter()
        self.spec = make_spec()

    def test_build_cluster_train_job_has_command_not_ecr_scripts(self):
        job = self.adapter.build_cluster_job(
            "train", self.spec, train_seed=1, job_id="t1"
        )
        self.assertEqual(job["mode"], "train")
        self.assertIsInstance(job["command"], list)
        self.assertTrue(job["command"])
        self.assertTrue(job["workdir"])
        self.assertIn("checkpoint.json", job["upload"])
        self.assertIn("fingerprint.json", job["upload"])
        joined = " ".join(job["command"])
        self.assertNotIn("ecr_seed.sh", joined)
        self.assertNotIn("ecr_test.sh", joined)
        self.assertIn("train_rec.py", joined)
        self.assertIn("_sg_write_fingerprint.py", joined)

    def test_build_cluster_evaluate_job_lists_upload(self):
        job = self.adapter.build_cluster_job(
            "evaluate",
            self.spec,
            infer_seed=0,
            checkpoint_path="/ckpt/best",
            job_id="e1",
        )
        self.assertEqual(job["mode"], "evaluate")
        self.assertEqual(job["upload"], [RANK_DUMP, "fingerprint.json"])
        joined = " ".join(job["command"])
        self.assertIn("--test", joined)
        self.assertIn("flock", joined)

    def test_score_uploaded_uses_backend_selected_metrics_only(self):
        metrics = self.adapter.score_uploaded(
            {RANK_DUMP: sample_dump()}, ["recall@1", "auc"]
        )
        self.assertEqual(set(metrics), {"recall@1", "auc"})
        self.assertGreaterEqual(metrics["recall@1"], 0.0)
        self.assertLessEqual(metrics["recall@1"], 1.0)
        self.assertGreaterEqual(metrics["auc"], 0.0)
        self.assertLessEqual(metrics["auc"], 1.0)

    def test_score_uploaded_rejects_unknown_metrics(self):
        with self.assertRaises(ValueError):
            self.adapter.score_uploaded({RANK_DUMP: sample_dump()}, ["not_a_metric"])

    def test_runner_builds_jobs_via_adapter(self):
        jobs = build_cluster_jobs(self.adapter, self.spec, train_seed=1)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["mode"], "train")
        evals = build_cluster_jobs(
            self.adapter, self.spec, train_seed=1, checkpoint_path="/ckpt/best"
        )
        self.assertEqual(len(evals), 2)
        self.assertTrue(all(job["mode"] == "evaluate" for job in evals))

    def test_finalize_scores_and_attaches_fingerprint(self):
        agent_result = {
            "job_id": "e1",
            "slurm_job_id": "123",
            "mode": "evaluate",
            "status": "completed",
            "infer_seed": 0,
            "artifacts": {RANK_DUMP: sample_dump()},
        }
        with mock.patch.object(
            self.adapter,
            "fingerprint",
            return_value={"adapter": "ecr", "ecr_commit": "abc"},
        ):
            final = finalize_cluster_result(
                self.adapter, self.spec, agent_result, infer_seed=0
            )
        self.assertEqual(final["status"], "completed")
        self.assertIn("0", final["metrics"])
        self.assertEqual(set(final["metrics"]["0"]), set(self.spec.metrics))
        self.assertEqual(final["fingerprint"]["adapter"], "ecr")
        self.assertEqual(final["fingerprint"]["ecr_commit"], "abc")

    def test_finalize_reads_path_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / RANK_DUMP
            path.write_text(sample_dump(), encoding="utf-8")
            agent_result = {
                "job_id": "e2",
                "mode": "evaluate",
                "status": "completed",
                "artifacts": {RANK_DUMP: str(path)},
            }
            with mock.patch.object(
                self.adapter, "fingerprint", return_value={"adapter": "ecr"}
            ):
                final = finalize_cluster_result(self.adapter, self.spec, agent_result)
        self.assertEqual(final["status"], "completed")
        self.assertIn("ndcg@10", final["metrics"]["0"])


if __name__ == "__main__":
    unittest.main()
