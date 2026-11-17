"""Transport-only Slurm agent: runs payload commands, uploads files, never scores."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent import slurm_agent


class SlurmAgentTransportTests(unittest.TestCase):
    def test_submit_requires_command_list(self):
        with self.assertRaises(ValueError):
            slurm_agent.submit({"workdir": "/tmp"})
        with self.assertRaises(ValueError):
            slurm_agent.submit({"command": "ecr_seed.sh"})

    def test_submit_uses_job_command_not_hardcoded_ecr(self):
        with mock.patch.object(slurm_agent, "sbatch", return_value="42") as sbatch:
            job = {
                "command": ["--wrap=echo hi", "--gres=gpu:1"],
                "workdir": tempfile.mkdtemp(),
            }
            slurm_id, work = slurm_agent.submit(job)
        self.assertEqual(slurm_id, "42")
        self.assertEqual(Path(work), Path(job["workdir"]))
        sbatch.assert_called_once_with(job["command"], cwd=Path(job["workdir"]))
        # Hardcoded ECR helper scripts must not reappear.
        joined = " ".join(job["command"])
        self.assertNotIn("ecr_seed.sh", joined)
        self.assertNotIn("ecr_test.sh", joined)

    def test_finish_uploads_artifacts_without_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dump = work / "rank_dump.jsonl"
            dump.write_text(
                json.dumps(
                    {"ranks": [1, 2], "label": 1, "sent": 1, "score": 0.9}
                )
                + "\n",
                encoding="utf-8",
            )
            agent = slurm_agent.Agent(api=None)
            job = {
                "job_id": "j1",
                "mode": "evaluate",
                "upload": ["rank_dump.jsonl"],
            }
            agent.inflight["99"] = (job, work)
            reported = []
            agent.report = reported.append  # type: ignore[method-assign]
            agent.finish("99", "COMPLETED")

        self.assertEqual(len(reported), 1)
        result = reported[0]
        self.assertEqual(result["status"], "completed")
        self.assertIn("artifacts", result)
        self.assertIn("rank_dump.jsonl", result["artifacts"])
        self.assertNotIn("metrics", result)

    def test_agent_module_has_no_score_helpers(self):
        self.assertFalse(hasattr(slurm_agent, "score"))
        self.assertFalse(hasattr(slurm_agent, "collect"))


if __name__ == "__main__":
    unittest.main()
