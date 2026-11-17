from pathlib import Path
import streamlit as st

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="SeedGuard", page_icon=str(ASSETS / "logo.svg"))
st.logo(str(ASSETS / "wordmark.svg"), size="large")

pages = [
    st.Page("pages/runner.py", title="Runner"),
    st.Page("pages/results.py", title="Results"),
]
st.navigation(pages).run()
