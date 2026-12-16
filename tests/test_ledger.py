from __future__ import annotations

import hashlib
import json
import unittest
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

from src.db.experiments import (
    _requeue_expired_leases,
    complete_experiment,
    create_experiment,
    request_cancel,
    save_experiment_job,
)
from src.db.ledger import GENESIS_HASH, append_entry


class _Cursor:
    def __init__(self, rows: Any):
        self.rows = iter(rows)
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *_args: Any):
        return False

    def execute(self, query: Any, params: Any = None):
        self.queries.append((query, params))

    def fetchone(self):
        return next(self.rows)

    def fetchall(self):
        return next(self.rows)


class _Connection:
    def __init__(self, rows: Any):
        self.cursor_instance = _Cursor(rows)

    def cursor(self):
        return self.cursor_instance


class AppendLedgerEntryTests(unittest.TestCase):
    def test_appends_genesis_entry_with_hash_of_stored_fields(self):
        connection = _Connection([None, (1, "entry-id")])

        entry = append_entry(connection, "RUN", {"train_seed": 2})

        insert_params = connection.cursor_instance.queries[2][1]
        timestamp_text = (
            insert_params[0].isoformat(timespec="microseconds").replace("+00:00", "Z")
        )
        hash_input = {
            "event_type": "RUN",
            "payload": {"train_seed": 2},
            "prev_hash": GENESIS_HASH,
            "timestamp": timestamp_text,
        }
        expected_hash = (
            "sha256:"
            + hashlib.sha256(
                json.dumps(
                    hash_input,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
        )

        self.assertEqual(entry["sequence_id"], 1)
        self.assertEqual(entry["entry_id"], "entry-id")
        self.assertEqual(entry["prev_hash"], GENESIS_HASH)
        self.assertEqual(entry["current_hash"], expected_hash)
        self.assertEqual(
            connection.cursor_instance.queries[0][1], (0x5345454447554152,)
        )

    def test_chains_to_previous_entry(self):
        connection = _Connection([("sha256:previous",), (2, "next-entry")])

        entry = append_entry(connection, "FAILED", {"status": "failed"})

        self.assertEqual(entry["prev_hash"], "sha256:previous")

    def test_rejects_non_json_payload_before_database_access(self):
        connection = _Connection([])

        with self.assertRaises(ValueError):
            _ = append_entry(connection, "RUN", {"metric": float("nan")})

        self.assertEqual(connection.cursor_instance.queries, [])


class SaveExperimentJobLedgerTests(unittest.TestCase):
    def test_new_job_adds_one_ledger_entry_with_run_provenance(self):
        connection = _Connection(
            [None, ("job-id",), ("config-hash", "dummy", "linear")]
        )
        result = {
            "status": "completed",
            "split_seed": 4,
            "metrics": {"1": {"mse": 0.2}},
            "checkpoint_hash": "checkpoint-hash",
            "split_hash": "split-hash",
            "fingerprint": {"dataset_hash": "dataset-hash"},
        }

        with patch("src.db.experiments.append_entry") as append:
            saved = save_experiment_job(
                connection,
                "experiment-id",
                train_seed=3,
                attempt=1,
                result=result,
                agent_id="agent-1",
            )

        self.assertTrue(saved["stored"])
        append.assert_called_once()
        args = append.call_args.args
        self.assertEqual(args[1], "RUN")
        self.assertEqual(args[2]["run"]["config_hash"], "config-hash")
        self.assertEqual(args[2]["run"]["agent_id"], "agent-1")
        self.assertEqual(args[2]["run"]["infer_seeds"], ["1"])
        self.assertEqual(
            args[2]["provenance"]["fingerprint"]["details"]["dataset_hash"],
            "dataset-hash",
        )
        self.assertEqual(args[2]["provenance"]["fingerprint"]["status"], "available")
        self.assertEqual(args[2]["results"]["checkpoint_hash"], "checkpoint-hash")

    def test_missing_worker_fingerprint_is_explicit(self):
        connection = _Connection(
            [None, ("job-id",), ("config-hash", "dummy", "linear")]
        )

        with patch("src.db.experiments.append_entry") as append:
            _ = save_experiment_job(
                connection,
                "experiment-id",
                train_seed=3,
                attempt=1,
                result={"status": "failed"},
            )

        fingerprint = append.call_args.args[2]["provenance"]["fingerprint"]
        self.assertEqual(fingerprint["status"], "unavailable")
        self.assertEqual(
            fingerprint["error"]["message"], "worker did not report a fingerprint"
        )

    def test_idempotent_job_submission_does_not_add_ledger_entry(self):
        connection = _Connection([("job-id", "completed")])

        with patch("src.db.experiments.append_entry") as append:
            saved = save_experiment_job(
                connection,
                "experiment-id",
                train_seed=3,
                attempt=1,
                result={"status": "completed"},
            )

        self.assertFalse(saved["stored"])
        append.assert_not_called()


class ExpiredLeaseLedgerTests(unittest.TestCase):
    def test_expired_lease_is_logged_as_unknown_work(self):
        expired_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
        connection = _Connection(
            [
                [
                    (
                        "experiment-id",
                        "agent-1",
                        expired_at,
                        False,
                        "config-hash",
                        "dummy",
                        "linear",
                    )
                ]
            ]
        )

        with patch("src.db.experiments.append_entry") as append:
            _requeue_expired_leases(connection, expired_at)

        append.assert_called_once()
        event_type, payload = append.call_args.args[1:]
        self.assertEqual(event_type, "LEASE_EXPIRED")
        self.assertEqual(payload["lease"]["in_flight_job"], "unknown")
        self.assertEqual(payload["lease"]["disposition"], "requeued")
        self.assertEqual(payload["provenance"]["fingerprint"]["status"], "unavailable")

    def test_expired_cancelled_lease_logs_terminal_event(self):
        expired_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
        connection = _Connection(
            [
                [
                    (
                        "experiment-id",
                        "agent-1",
                        expired_at,
                        True,
                        "config-hash",
                        "dummy",
                        "linear",
                    )
                ]
            ]
        )

        with patch("src.db.experiments.append_entry") as append:
            _requeue_expired_leases(connection, expired_at)

        self.assertEqual(
            [call.args[1] for call in append.call_args_list],
            ["LEASE_EXPIRED", "EXPERIMENT_CANCELLED"],
        )
        terminal_payload = append.call_args_list[1].args[2]
        self.assertEqual(terminal_payload["source"], "lease_expiry")
        self.assertEqual(terminal_payload["last_lease_holder"], "agent-1")


class ExperimentLifecycleLedgerTests(unittest.TestCase):
    def test_create_experiment_preregisters_spec(self):
        created_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
        connection = _Connection(
            [("config-hash",), ("experiment-id", "queued", created_at)]
        )
        config = {"adapter": "dummy", "backbone": "linear", "dataset": "tiny"}

        with (
            patch("src.db.experiments.save_spec", return_value=("spec-id", "legacy")),
            patch("src.db.experiments.append_entry") as append,
        ):
            created = create_experiment(
                connection,
                config,
                target_agent="agent-1",
            )

        self.assertEqual(created["experiment_id"], "experiment-id")
        append.assert_called_once()
        event_type, payload = append.call_args.args[1:]
        self.assertEqual(event_type, "EXPERIMENT_PREREGISTERED")
        self.assertEqual(payload["spec_id"], "spec-id")
        self.assertEqual(payload["config_hash"], "config-hash")
        self.assertEqual(payload["spec"], config)
        self.assertEqual(payload["target_agent"], "agent-1")

    def test_running_cancel_logs_request_without_terminal_event(self):
        connection = _Connection([("running", "agent-1")])

        with patch("src.db.experiments.append_entry") as append:
            self.assertTrue(request_cancel(connection, "experiment-id"))

        append.assert_called_once()
        event_type, payload = append.call_args.args[1:]
        self.assertEqual(event_type, "CANCEL_REQUESTED")
        self.assertEqual(payload["lease_holder"], "agent-1")
        self.assertEqual(payload["status"], "running")

    def test_queued_cancel_logs_request_and_terminal_event(self):
        connection = _Connection([("cancelled", None)])

        with patch("src.db.experiments.append_entry") as append:
            self.assertTrue(request_cancel(connection, "experiment-id"))

        self.assertEqual(
            [call.args[1] for call in append.call_args_list],
            ["CANCEL_REQUESTED", "EXPERIMENT_CANCELLED"],
        )

    def test_cancel_of_terminal_or_unknown_experiment_logs_nothing(self):
        connection = _Connection([None])

        with patch("src.db.experiments.append_entry") as append:
            self.assertFalse(request_cancel(connection, "experiment-id"))

        append.assert_not_called()

    def test_terminal_transition_is_logged(self):
        connection = _Connection([("experiment-id",)])

        with patch("src.db.experiments.append_entry") as append:
            self.assertTrue(
                complete_experiment(
                    connection,
                    "experiment-id",
                    status="completed",
                    stop_info={"reason": "finished"},
                    agent_id="agent-1",
                )
            )

        append.assert_called_once()
        event_type, payload = append.call_args.args[1:]
        self.assertEqual(event_type, "EXPERIMENT_COMPLETED")
        self.assertEqual(payload["agent_id"], "agent-1")
        self.assertEqual(payload["stop_info"], {"reason": "finished"})


if __name__ == "__main__":
    _ = unittest.main()
