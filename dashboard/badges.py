"""The status badges of the Results page, kept up to date while an experiment is running."""

import streamlit as st

from dashboard import api
from src.results import ExperimentResult

COLORS = {
    "running": "blue",
    "completed": "green",
    "failed": "red",
    "cancelled": "orange",
}
LIVE = ("queued", "running")
POLL = "10s"


def _state(result):
    """What the badges show: when this changes, the whole page needs to be redrawn."""
    return result.status, len(result.done), len(result.failed)


def show_badges(experiment_id, detail, result):
    """Status, jobs done and left, failures and the agent. Polls the API while the run is live
    and reruns the page as soon as a job finishes or the status changes."""
    status = result.status or "unknown"
    color = COLORS.get(status, "gray")

    @st.fragment(run_every=POLL if status in LIVE else None)
    def badges():
        if status in LIVE:
            try:
                latest = ExperimentResult.from_detail(api.get_experiment(experiment_id))
            except RuntimeError:
                latest = result  # keep what is shown; the next poll tries again
            if _state(latest) != _state(result):
                st.rerun()
        with st.container(horizontal=True):
            st.badge(status.capitalize(), color=color)
            st.badge(result.progress_label(), color=color)
            if result.failed:
                st.badge(f"{len(result.failed)} failed", color="red")
            agent = detail.get("lease_holder") or detail.get("target_agent")
            if agent:
                st.badge(agent, color="gray", icon=":material/dns:")

    badges()
