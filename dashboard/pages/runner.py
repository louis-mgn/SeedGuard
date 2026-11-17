import re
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

name = st.text_input("Experiment name", placeholder="defaults to the config file name")

if st.button(
    "Run experiment", type="primary", width="stretch", disabled=config is None
):
    default_name = re.sub(r"\.ya?ml$", "", config[0])
    try:
        with st.spinner("Training and evaluating..."):
            response = requests.post(
                f"{API_URL}/experiment/run",
                json={"config": config[1], "name": name.strip() or default_name},
                timeout=None,
            )
    except requests.ConnectionError:
        st.error("The API call failed")
        st.stop()

    if response.ok:
        st.success("Done. Checkout the results on the Results page.")
    else:
        st.error(response.json().get("detail", response.text))
