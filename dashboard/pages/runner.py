import time
import streamlit as st
from dashboard import api, form

st.title("Runnner")

# Upload: a config file
uploaded = st.file_uploader("Drop a config here", type=["yaml", "yml"])
if uploaded is not None:
    st.session_state["config_text"] = uploaded.getvalue().decode("utf-8")

text = st.session_state.get("config_text")
if text:
    form.fill_from_yaml(text)
    with st.expander("Config file", expanded=False):
        st.code(text, language="yaml")

values = form.config_form()

if st.button(
    "Run experiment",
    type="primary",
    width="stretch",
    disabled=not values["dataset"] or not values["metrics"],
):
    try:
        config = form.build_config(values)
    except ValueError:
        st.error(
            "Seeds must be whole numbers separated by commas, "
            "and hyperparameters must be numbers."
        )
        st.stop()

    try:
        experiment_id = api.queue_experiment(config)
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
