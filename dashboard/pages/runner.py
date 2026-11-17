import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Runnner")

uploaded = st.file_uploader("Drop a config here", type=["yaml", "yml"])
if uploaded is not None:
    st.session_state["config"] = (uploaded.name, uploaded.getvalue().decode("utf-8"))

config = st.session_state.get("config")
if config is not None:
    st.code(config[1], language="yaml")

if st.button(
    "Run experiment", type="primary", width="stretch", disabled=config is None
):
    try:
        with st.spinner("Training and evaluating..."):
            response = requests.post(
                f"{API_URL}/experiment/run",
                json={"config": config[1]},
                timeout=None,
            )
    except requests.ConnectionError:
        st.error("The API call failed")
        st.stop()

    if response.ok:
        jobs = list(response.json()["jobs"].values())
        failed = [job for job in jobs if job.get("status") != "completed"]

        if not failed:
            st.success("Done. Checkout the results on the Results page.")
        else:
            reason = failed[0].get("error", "").strip().splitlines()[-1:]
            message = (
                f"Done, but {len(failed)} of {len(jobs)} seeds failed. "
                f"First error: {reason[0] if reason else 'unknown'}"
            )
            (st.error if len(failed) == len(jobs) else st.warning)(message)
    else:
        st.error(
            response.json().get("detail", response.text)
            if "json" in response.headers.get("content-type", "")
            else response.text
        )
