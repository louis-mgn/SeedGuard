"""End-to-end cluster path: enqueue → lease → upload → finalize → seedN.json."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.adapters.base import Adapter, Manifest
from src.scheduler.backends import cluster as cluster_backend
from src.spec.schema import Spec


MANIFEST = Manifest(
    name="fake",
    backbones={"toy": {"library_model": "toy", "allowed_params": []}},
    valid_metrics=("recall@1", "auc"),
    stochastic_sources={"split": [], "train": ["init"], "infer": []},
)


class FakeClusterAdapter(Adapter):
    manifest = MANIFEST

    def _train(self, lib_cfg, spec, train_seed, split_seed, on_epoch):
        raise NotImplementedError("cluster tests use build_cluster_job only")

    def _evaluate(self, result, infer_seed, metrics):
        raise NotImplementedError("cluster tests use score_uploaded only")

    def fingerprint(self):
        return {"adapter": "fake", "source": "fallback"}

    def build_cluster_job(
        self,
        mode,
        spec,
        *,
        train_seed=None,
        infer_seed=None,
        checkpoint_path=None,
        job_id=None,
    ):
        if mode == "train":
            return {
                "job_id": job_id or f"fake-train-{train_seed}",
                "mode": "train",
                "train_seed": train_seed,
                "command": ["--wrap=fake-train", f"--seed={train_seed}"],
                "workdir": f"/tmp/fake/seed{train_seed}",
                "upload": ["checkpoint.json", "fingerprint.json"],
            }
        if mode == "evaluate":
            return {
                "job_id": job_id or f"fake-eval-{train_seed}-{infer_seed}",
                "mode": "evaluate",
                "train_seed": train_seed,
                "infer_seed": infer_seed,
                "checkpoint_path": checkpoint_path,
                "command": [
                    "--wrap=fake-eval",
                    f"--ckpt={checkpoint_path}",
                    f"--infer={infer_seed}",
                ],
                "workdir": f"/tmp/fake/eval-{train_seed}-{infer_seed}",
                "upload": ["rank_dump.jsonl", "fingerprint.json"],
            }
        raise ValueError(mode)

    def _score_uploaded(self, artifacts, metrics):
        rows = [
            json.loads(line)
            for line in str(artifacts["rank_dump.jsonl"]).splitlines()
            if line.strip()
        ]
        # Deterministic toy score from first label so tests can assert values.
        return {name: float(rows[0]["label"]) / 10.0 for name in metrics}


def make_spec(**overrides):
    payload = {
        "adapter": "fake",
        "backbone": "toy",
        "dataset": "synthetic",
        "hyperparameters": {},
        "seeds": {"train": [1], "infer": [0, 1]},
        "metrics": ["recall@1", "auc"],
    }
    payload.update(overrides)
    return Spec.model_validate(payload)


def sample_dump(label: int = 3) -> str:
    rows = [
        {"ranks": [label, 9], "label": label, "sent": 1, "score": 0.9},
        {"ranks": [1, 2], "label": 99, "sent": 0, "score": 0.1},
    ]
    return "\n".join(json.dumps(row) for row in rows) + "\n"


class ClusterLeaseFinalizeFlowTests(unittest.TestCase):
    def setUp(self):
        cluster_backend.reset_cluster_state()
        self.adapter = FakeClusterAdapter()
        self.spec = make_spec()
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name) / "exp1"

    def tearDown(self):
        cluster_backend.reset_cluster_state()
        self.tmp.cleanup()

    def test_full_lease_upload_finalize_writes_seed_json(self):
        with mock.patch.object(
            cluster_backend, "load_adapter", return_value=self.adapter
        ):
            summary = cluster_backend.start_cluster_experiment(
                self.adapter, self.spec, self.out_dir, experiment_id="exp1"
            )
            self.assertEqual(summary["backend"], "cluster")
            self.assertEqual(summary["queued_jobs"], ["fake-seed1-train"])

            leased = cluster_backend.lease_job()
            self.assertIsNotNone(leased)
            self.assertEqual(leased["mode"], "train")
            self.assertEqual(leased["command"][0], "--wrap=fake-train")
            self.assertIn("checkpoint.json", leased["upload"])
            self.assertIn("fingerprint.json", leased["upload"])

            train_fp = {
                "adapter": "fake",
                "ecr_commit": "cluster-node",
                "source": "upload",
            }
            train_result = cluster_backend.submit_agent_result(
                leased["job_id"],
                {
                    "status": "completed",
                    "mode": "train",
                    "artifacts": {
                        "checkpoint.json": json.dumps(
                            {
                                "checkpoint_path": "/ckpt/best",
                                "checkpoint_hash": "abc123",
                            }
                        ),
                        "fingerprint.json": json.dumps(train_fp),
                    },
                },
            )
            self.assertEqual(len(train_result["enqueued"]), 2)
            self.assertEqual(
                train_result["finalized"]["fingerprint"]["source"], "upload"
            )
            self.assertIsNone(train_result["seed_record"])

            # Fallback fingerprint must not run when upload is present.
            with mock.patch.object(
                self.adapter, "fingerprint", side_effect=AssertionError("fallback")
            ):
                for infer_seed, label in ((0, 4), (1, 6)):
                    job = cluster_backend.lease_job()
                    self.assertEqual(job["mode"], "evaluate")
                    self.assertEqual(job["infer_seed"], infer_seed)
                    self.assertIn("/ckpt/best", " ".join(job["command"]))
                    done = cluster_backend.submit_agent_result(
                        job["job_id"],
                        {
                            "status": "completed",
                            "mode": "evaluate",
                            "infer_seed": infer_seed,
                            "artifacts": {
                                "rank_dump.jsonl": sample_dump(label),
                                "fingerprint.json": json.dumps(
                                    {
                                        "adapter": "fake",
                                        "source": "upload",
                                        "infer": infer_seed,
                                    }
                                ),
                            },
                        },
                    )

            seed_path = self.out_dir / "seed1.json"
            self.assertTrue(seed_path.is_file())
            record = json.loads(seed_path.read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["checkpoint_path"], "/ckpt/best")
            self.assertEqual(record["checkpoint_hash"], "abc123")
            self.assertEqual(set(record["metrics"]), {"0", "1"})
            self.assertEqual(record["metrics"]["0"]["recall@1"], 0.4)
            self.assertEqual(record["metrics"]["1"]["recall@1"], 0.6)
            self.assertEqual(record["fingerprint"]["source"], "upload")
            self.assertEqual(done["seed_record"]["train_seed"], 1)
            self.assertIsNone(cluster_backend.lease_job())

    def test_api_lease_and_result_routes(self):
        from src.api import main as api_main

        cluster_backend.reset_cluster_state()
        with mock.patch.object(
            cluster_backend, "load_adapter", return_value=self.adapter
        ):
            start = cluster_backend.start_cluster_experiment(
                self.adapter, self.spec, self.out_dir, experiment_id="api-exp"
            )
            leased = api_main.agent_lease_job({})
            self.assertEqual(leased["job_id"], start["queued_jobs"][0])

            body = api_main.AgentJobResult(
                status="completed",
                mode="train",
                artifacts={
                    "checkpoint.json": json.dumps(
                        {"checkpoint_path": "/ckpt/best", "checkpoint_hash": "h"}
                    ),
                    "fingerprint.json": json.dumps(
                        {"adapter": "fake", "source": "upload"}
                    ),
                },
            )
            posted = api_main.agent_submit_result(leased["job_id"], body)
            self.assertEqual(len(posted["enqueued"]), 2)


class ECRClusterArtifactContractTests(unittest.TestCase):
    def test_evaluate_job_writes_fingerprint_and_unique_dump(self):
        from src.adapters.ecr.executor import (
            FINGERPRINT_FILE,
            RANK_DUMP,
            ECRAdapter,
        )

        adapter = ECRAdapter()
        spec = Spec.model_validate(
            {
                "adapter": "ecr",
                "backbone": "ecr",
                "dataset": "redial",
                "hyperparameters": {"num_train_epochs": 1},
                "seeds": {"train": [1], "infer": [0]},
                "metrics": ["recall@1", "auc"],
            }
        )
        job = adapter.build_cluster_job(
            "evaluate",
            spec,
            train_seed=1,
            infer_seed=0,
            checkpoint_path="/ckpt/best",
        )
        self.assertEqual(job["upload"], [RANK_DUMP, FINGERPRINT_FILE])
        joined = " ".join(job["command"])
        self.assertIn("flock", joined)
        # Per-job dump path is embedded in the wrap (JSON-escaped on Windows).
        self.assertIn(Path(job["workdir"]).name, joined)
        self.assertIn(RANK_DUMP, joined)
        self.assertIn("_sg_write_fingerprint.py", joined)

    def test_train_job_uploads_checkpoint_and_fingerprint(self):
        from src.adapters.ecr.executor import (
            CHECKPOINT_FILE,
            FINGERPRINT_FILE,
            ECRAdapter,
        )

        adapter = ECRAdapter()
        spec = Spec.model_validate(
            {
                "adapter": "ecr",
                "backbone": "ecr",
                "dataset": "redial",
                "hyperparameters": {"num_train_epochs": 1},
                "seeds": {"train": [7], "infer": [0]},
                "metrics": ["auc"],
            }
        )
        job = adapter.build_cluster_job("train", spec, train_seed=7)
        self.assertEqual(job["upload"], [CHECKPOINT_FILE, FINGERPRINT_FILE])
        joined = " ".join(job["command"])
        self.assertIn("_sg_write_checkpoint.py", joined)
        self.assertIn("_sg_write_fingerprint.py", joined)

    def test_finalize_prefers_uploaded_fingerprint(self):
        from runner.run import finalize_cluster_result
        from src.adapters.ecr.executor import RANK_DUMP

        adapter = FakeClusterAdapter()
        spec = make_spec()
        artifacts = {
            RANK_DUMP: sample_dump(5),
            "fingerprint.json": json.dumps(
                {"adapter": "fake", "source": "cluster-node"}
            ),
        }
        with mock.patch.object(
            adapter, "fingerprint", side_effect=AssertionError("fallback")
        ):
            final = finalize_cluster_result(
                adapter,
                spec,
                {
                    "status": "completed",
                    "mode": "evaluate",
                    "infer_seed": 0,
                    "artifacts": artifacts,
                },
            )
        self.assertEqual(final["fingerprint"]["source"], "cluster-node")


if __name__ == "__main__":
    unittest.main()
