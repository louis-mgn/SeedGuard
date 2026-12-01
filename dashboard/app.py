from pathlib import Path

import streamlit as st

from dashboard import api
from dashboard.theme_ui import (
    apply_app_theme_css,
    get_app_theme,
    render_sidebar_theme_toggle,
)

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
# Global Dark/Light at sidebar bottom — charts and page CSS follow this.
mode = render_sidebar_theme_toggle()
apply_app_theme_css(mode or get_app_theme())
page.run()
