import unittest
from unittest import mock

import requests
from streamlit.testing.v1 import AppTest

from dashboard import api
from dashboard.badges import _state
from dashboard.graphs import seed_scores_table
from src.results import ExperimentResult


def checkpointed(seed, score, status="completed"):
    return {
        "train_seed": seed,
        "status": status,
        "checkpoint_hash": f"hash{seed}",
        "metrics": {"0": {"acc": score}},
    }


class SeedScoresTableTests(unittest.TestCase):
    def test_baseline_adds_diff_and_diff_over_std(self):
        result = ExperimentResult(
            "x", [checkpointed(1, 0.8), checkpointed(2, 0.9), checkpointed(3, 1.0)]
        )
        table = seed_scores_table(result, ["acc"], {"acc": 0.85})
        row = table.iloc[0]
        self.assertAlmostEqual(row["MEAN"], 0.9)
        self.assertAlmostEqual(row["STD"], 0.1)
        self.assertAlmostEqual(row["DIFF"], 0.05)  # model mean minus baseline
        self.assertAlmostEqual(row["DIFF / STD"], 0.5)

    def test_no_baseline_means_no_baseline_columns(self):
        result = ExperimentResult("x", [checkpointed(1, 0.8), checkpointed(2, 0.9)])
        self.assertNotIn("DIFF", seed_scores_table(result, ["acc"], {}).columns)

    def test_identical_seeds_have_no_diff_over_std(self):
        result = ExperimentResult("x", [checkpointed(1, 0.8), checkpointed(2, 0.8)])
        row = seed_scores_table(result, ["acc"], {"acc": 0.5}).iloc[0]
        self.assertAlmostEqual(row["DIFF"], 0.3)
        self.assertTrue(
            row["DIFF / STD"] is None or row["DIFF / STD"] != row["DIFF / STD"]
        )


class BadgeChangeTests(unittest.TestCase):
    def test_the_page_redraws_when_a_job_or_the_status_changes(self):
        one = ExperimentResult("x", [checkpointed(1, 0.8)], 3, "running")
        two = ExperimentResult(
            "x", [checkpointed(1, 0.8), checkpointed(2, 0.9)], 3, "running"
        )
        done = ExperimentResult("x", two.jobs, 3, "completed")
        failed = ExperimentResult(
            "x", [*one.jobs, checkpointed(2, 0.9, "failed")], 3, "running"
        )
        self.assertEqual(_state(one), _state(one))
        self.assertNotEqual(_state(one), _state(two))
        self.assertNotEqual(_state(two), _state(done))
        self.assertNotEqual(_state(one), _state(failed))


class ApiErrorTests(unittest.TestCase):
    def test_a_timeout_becomes_the_same_error_as_a_refused_connection(self):
        for error in (requests.ReadTimeout, requests.ConnectionError):
            with mock.patch("requests.request", side_effect=error):
                with self.assertRaises(RuntimeError):
                    api.send_request("GET", "/experiments/x")


def form_app():
    import streamlit as st

    from dashboard import api, form

    agents = {"cosmins_agent": ["ck1", "ck2", "ck3"], "idle_agent": []}
    offline = st.session_state.get("offline")  # the busy agent stops reporting
    manifest = {
        "backbones": {
            "b": {
                "allowed_params": {
                    "learning_rate": 0.1,
                    "mc_dropout": True,
                    "mc_passes": 10,
                }
            }
        },
        "dataset": ["d"],
        "valid_metrics": ["acc"],
        "stochastic_sources": {"infer": []},
        "evaluation_params": ["mc_dropout", "mc_passes"],
    }
    api.list_adapters = lambda: ["ecr"]
    api.get_adapter = lambda name: manifest
    api.list_agents = lambda: [
        {
            "agent_id": name,
            "online": not (offline and name == "cosmins_agent"),
            "adapters": ["ecr"],
            "checkpoints": {"ecr": found},
        }
        for name, found in agents.items()
    ]
    # An offline agent reports nothing; the API then falls back to its own local artifacts
    api.list_checkpoints = lambda adapter, agent_id=None: (
        ["local-artifact"] if offline else agents.get(agent_id, [])
    )
    values = form.config_form()
    st.session_state["built_config"] = form.build_config(values)


def open_form():
    return AppTest.from_function(form_app, default_timeout=30).run()


class AgentPickerTests(unittest.TestCase):
    def test_training_checkpoint_name_is_included_in_the_config(self):
        at = open_form()
        at.text_input(key="checkpoint_name").set_value("sentiment").run()
        self.assertEqual(
            at.session_state["built_config"]["checkpoint_name"], "sentiment"
        )

    def test_evaluate_only_offers_agents_that_have_checkpoints(self):
        at = open_form()
        at.selectbox(key="mode").select("evaluate").run()
        self.assertEqual(at.selectbox(key="agent_id").options, ["cosmins_agent"])

    def test_chosen_agent_and_its_checkpoints_survive_going_offline(self):
        at = open_form()
        at.selectbox(key="mode").select("evaluate").run()
        at.multiselect(key="checkpoints").select("ck1").select("ck2").run()

        at.session_state["offline"] = True
        at.multiselect(key="metrics").select("acc").run()
        self.assertEqual(at.selectbox(key="agent_id").value, "cosmins_agent")
        self.assertEqual(
            at.selectbox(key="agent_id").options, ["cosmins_agent (offline)"]
        )
        self.assertEqual(at.multiselect(key="checkpoints").value, ["ck1", "ck2"])
        self.assertEqual(
            at.multiselect(key="checkpoints").options, ["ck1", "ck2", "ck3"]
        )

        at.session_state["offline"] = False
        at.multiselect(key="metrics").select("acc").run()
        self.assertEqual(at.selectbox(key="agent_id").options, ["cosmins_agent"])
        self.assertEqual(at.multiselect(key="checkpoints").value, ["ck1", "ck2"])

    def test_a_train_run_is_never_pinned_to_an_offline_agent(self):
        at = open_form()
        at.selectbox(key="agent_id").select("cosmins_agent").run()

        at.session_state["offline"] = True
        at.multiselect(key="metrics").select("acc").run()
        self.assertEqual(at.selectbox(key="agent_id").value, "Any available")

    def test_evaluate_exposes_only_inference_hyperparameters_and_submits_them(self):
        at = open_form()
        at.selectbox(key="mode").select("evaluate").run()

        self.assertIn("hp_mc_dropout", at.session_state)
        self.assertIn("hp_mc_passes", at.session_state)
        self.assertNotIn("hp_learning_rate", at.session_state)

        at.text_input(key="hp_mc_dropout").set_value("false")
        at.text_input(key="hp_mc_passes").set_value("1").run()

        self.assertEqual(
            at.session_state["built_config"]["hyperparameters"],
            {"mc_dropout": False, "mc_passes": 1},
        )


if __name__ == "__main__":
    _ = unittest.main()
