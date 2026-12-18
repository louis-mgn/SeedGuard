from __future__ import annotations

import unittest

from runner.run import run_job
from src.spec.schema import Spec


class _FingerprintAdapter:
    def __init__(self, fingerprint_error: Exception | None = None):
        self.calls = []
        self.fingerprint_error = fingerprint_error

    def fingerprint(self):
        self.calls.append("fingerprint")
        if self.fingerprint_error:
            raise self.fingerprint_error
        return {"python": "3.14"}

    def train(self, _spec, _unit, _split_seed):
        self.calls.append("train")
        raise RuntimeError("training failed")


def _spec() -> Spec:
    return Spec.model_validate(
        {
            "adapter": "dummy",
            "backbone": "linear",
            "dataset": "synthetic",
            "hyperparameters": {},
            "seeds": {"train": [1], "infer": [1]},
            "metrics": ["mse"],
        }
    )


class FingerprintCaptureTests(unittest.TestCase):
    def test_fingerprint_is_captured_before_training_and_normalized(self):
        adapter = _FingerprintAdapter()

        result = run_job(adapter, _spec(), 1)

        self.assertEqual(adapter.calls, ["fingerprint", "train"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["fingerprint"]["schema_version"], 1)
        self.assertEqual(result["fingerprint"]["status"], "available")
        self.assertEqual(result["fingerprint"]["details"], {"python": "3.14"})

    def test_fingerprint_failure_is_recorded_without_skipping_training(self):
        adapter = _FingerprintAdapter(ValueError("provenance unavailable"))

        result = run_job(adapter, _spec(), 1)

        self.assertEqual(adapter.calls, ["fingerprint", "train"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["fingerprint"]["status"], "unavailable")
        self.assertEqual(
            result["fingerprint"]["error"]["message"], "provenance unavailable"
        )


if __name__ == "__main__":
    _ = unittest.main()
