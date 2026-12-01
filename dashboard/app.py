from __future__ import annotations
from pathlib import Path
import sys

# Repo root on sys.path so `dashboard.*` and `src.*` import cleanly.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402
from dashboard import api  # noqa: E402

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="SeedGuard", page_icon=str(ASSETS / "logo.svg"))
st.logo(str(ASSETS / "wordmark.svg"), size="large")
st.html(ASSETS / "style.css")

pages = [
    st.Page("pages/runner.py", title="Runner"),
    st.Page("pages/results.py", title="Results"),
]
page = st.navigation(pages)
st.sidebar.caption(f"API: `{api.API_URL}`")
page.run()
