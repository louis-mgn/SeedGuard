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
    disabled=not values["dataset"]
    or not values["metrics"]
    or (values["mode"] == "evaluate" and not values.get("agent_id")),
):
    try:
        config = form.build_config(values)
    except ValueError:
        st.error(
            "Seeds must be whole numbers separated by commas, "
            "and hyperparameters must be numbers, true or false."
        )
        st.stop()

    try:
        experiment_id = api.queue_experiment(config, values.get("agent_id"))
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    st.success(f"Queued as `{experiment_id}`. Follow it on the Results page.")
