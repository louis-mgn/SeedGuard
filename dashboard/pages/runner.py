import time
import streamlit as st
from dashboard import api

st.title("Runnner")

# Stores the uploaded file in the session so the config can be read from it
uploaded = st.file_uploader("Drop a config here", type=["yaml", "yml"])
if uploaded is not None:
    st.session_state["config"] = (uploaded.name, uploaded.getvalue().decode("utf-8"))

# Fetches the data from the file saved in the session from the file uploader
config = st.session_state.get("config")
if config is not None:
    st.code(config[1], language="yaml")

if st.button(
    "Run experiment", type="primary", width="stretch", disabled=config is None
):
    try:
        experiment_id = api.queue_experiment(config[1])
        with st.spinner("Waiting for the agent to train and evaluate..."):
            status = "queued"
            while status in ("queued", "running"):
                time.sleep(2)
                status = api.get_experiment(experiment_id)["status"]

    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    if status == "completed":
        st.success("Completed. See the results on the Results page.")
    else:
        st.error(f"The experiment ended as {status}")
