"""CLI smoke for ``python -m runner.run`` (Step 3; no Slurm)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from runner.run import main


class RunnerCliTests(unittest.TestCase):
    def test_writes_completed_json_and_exits_zero(self):
        spec = Path("tests/dummy_linear.yaml")
        self.assertTrue(spec.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "seed1.json"
            code = main([str(spec), "--train-seed", "1", "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["train_seed"], 1)
            self.assertIn("metrics", payload)
            self.assertIn("fingerprint", payload)
