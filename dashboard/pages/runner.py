"""Runner page: upload a YAML experiment and start it.

Two modes
---------
**queue (Option 2, recommended)**
  ``POST /experiments`` only stores the experiment in Azure Postgres.
  A separate process — ``python -m agent.option2_agent`` — must be running
  to lease it, train seeds, and post results. The page then polls status.

**sync (legacy)**
  ``POST /experiment/run`` trains inside the API process and blocks until
  every seed finishes. Useful for a quick laptop demo without an agent.

Config file to upload
---------------------
Use a SeedGuard YAML such as ``tests/dummy_linear.yaml`` (dummy adapter).
ECR / other adapters need their own YAML and a matching agent ``--adapters``.
"""

from __future__ import annotations

import time

import requests
import streamlit as st
import yaml

from dashboard.api import API_URL, error_detail, get_json, post_json

st.title("Runner")

st.caption(f"API: `{API_URL}`")

# --- config upload: keep the last file in session_state across Streamlit reruns ---
uploaded = st.file_uploader(
    "Drop a config here (e.g. tests/dummy_linear.yaml)",
    type=["yaml", "yml"],
)
if uploaded is not None:
    st.session_state["config"] = (uploaded.name, uploaded.getvalue().decode("utf-8"))

config = st.session_state.get("config")
if config is not None:
    st.code(config[1], language="yaml")

mode = st.radio(
    "How to run",
    options=("queue", "sync"),
    format_func=lambda value: {
        "queue": "Queue for agent (Option 2) — recommended",
        "sync": "Run now inside the API (legacy sync)",
    }[value],
    horizontal=False,
)

# Stopping rule is agent-side (Case 1). Form values override YAML when enabled.
stopping: dict | None = None
use_form = False
if mode == "queue":
    st.subheader("Stopping rule")
    st.caption(
        "Sent with the experiment. Turn the form off to use a `stopping:` block "
        "from the YAML (if present). Form values override YAML when enabled."
    )
    use_form = st.checkbox("Set stopping in the form (overrides YAML)", value=True)
    if use_form:
        c1, c2, c3 = st.columns(3)
        metric = c1.text_input("metric", value="mse")
        min_seeds = c2.number_input("min_seeds", min_value=1, value=2, step=1)
        max_seeds = c3.number_input("max_seeds", min_value=1, value=2, step=1)
        c4, c5 = st.columns(2)
        batch_size = c4.number_input("batch_size", min_value=1, value=2, step=1)
        stability_threshold = c5.number_input(
            "stability_threshold", min_value=0.0, value=1.0, step=0.01, format="%.4f"
        )
        stopping = {
            "metric": metric.strip() or None,
            "min_seeds": int(min_seeds),
            "max_seeds": int(max_seeds),
            "batch_size": int(batch_size),
            "stability_threshold": float(stability_threshold),
        }

run_clicked = st.button(
    "Queue experiment" if mode == "queue" else "Run experiment",
    type="primary",
    width="stretch",
    disabled=config is None,
)

if run_clicked and config is not None:
    if mode == "sync":
        # Legacy path: API trains inline (no agent, no Slurm).
        try:
            with st.spinner("Training and evaluating inside the API..."):
                response = requests.post(
                    f"{API_URL}/experiment/run",
                    json={"config": config[1]},
                    timeout=None,
                )
        except requests.ConnectionError:
            st.error("The API is not running.")
            st.stop()

        if response.ok:
            jobs = list(response.json().get("jobs", {}).values())
            failed = [job for job in jobs if job.get("status") != "completed"]
            if not failed:
                st.success("Done. Open the Results page.")
            else:
                reason = failed[0].get("error", "").strip().splitlines()[-1:]
                message = (
                    f"Done, but {len(failed)} of {len(jobs)} seeds failed. "
                    f"First error: {reason[0] if reason else 'unknown'}"
                )
                (st.error if len(failed) == len(jobs) else st.warning)(message)
        else:
            st.error(error_detail(response))
        st.stop()

    # Option 2: queue only — training happens in option2_agent.
    body: dict = {"config": config[1]}
    if stopping is not None:
        body["stopping"] = stopping
    elif not use_form:
        # YAML may already contain stopping:; Spec validation on the API reads it.
        try:
            parsed = yaml.safe_load(config[1]) or {}
            if isinstance(parsed, dict) and parsed.get("stopping"):
                pass
        except yaml.YAMLError:
            pass

    try:
        response, payload = post_json("/experiments", body, expected=202, timeout=60)
    except requests.ConnectionError:
        st.error("The API is not running.")
        st.stop()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    experiment_id = payload["experiment_id"]
    st.session_state["last_experiment_id"] = experiment_id
    st.success(f"Queued `{experiment_id}`. Waiting for the agent…")
    st.info(
        "Keep `option2_agent` running (local or Slurm). "
        "Without an agent this experiment stays `queued`."
    )

    # Poll until the agent finishes or we time out (~3 minutes).
    status_box = st.empty()
    terminal = {"completed", "failed", "cancelled"}
    detail = {"status": "queued"}
    for _ in range(90):
        try:
            detail = get_json(f"/experiments/{experiment_id}")
        except RuntimeError as error:
            status_box.error(str(error))
            break
        status = detail.get("status", "?")
        jobs = detail.get("jobs") or []
        status_box.write(f"**Status:** `{status}` · jobs posted: **{len(jobs)}**")
        if status in terminal:
            break
        time.sleep(2)
    else:
        st.warning("Still running / queued. Open Results and refresh later.")

    if detail.get("status") == "completed":
        st.success("Experiment completed. Open the Results page.")
    elif detail.get("status") == "failed":
        st.error("Experiment failed. See Results for seed errors.")
    elif detail.get("status") == "cancelled":
        st.warning("Experiment was cancelled.")

# Persist last id so a Refresh button works after Streamlit reruns.
last_id = st.session_state.get("last_experiment_id")
if last_id and not run_clicked:
    st.divider()
    st.write(f"Last queued experiment: `{last_id}`")
    if st.button("Refresh status"):
        try:
            detail = get_json(f"/experiments/{last_id}")
            st.json(
                {
                    "status": detail.get("status"),
                    "stop_info": detail.get("stop_info"),
                    "jobs": len(detail.get("jobs") or []),
                }
            )
        except (requests.ConnectionError, RuntimeError) as error:
            st.error(str(error))
