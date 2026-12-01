"""Global Dark/Light appearance for the Streamlit dashboard.

Session key ``app_theme`` drives page CSS (surfaces) and matplotlib
``ChartTheme`` so charts and the shell stay in sync. Streamlit itself
cannot set theme from Python; we overlay the configured light/dark
surfaces from ``style.css`` / ``config.toml``.
"""

from __future__ import annotations

from typing import Literal

import streamlit as st

from dashboard.graphs import resolve_theme

AppThemeName = Literal["dark", "light"]
APP_THEME_KEY = "app_theme"
_TOGGLE_KEY = "app_theme_toggle"

_SECONDARY = {"dark": "#262730", "light": "#f0f2f6"}
_BORDER = {"dark": "#3d4450", "light": "#d6d9e0"}


def get_app_theme() -> AppThemeName:
    """Return the active global appearance (default dark)."""
    raw = st.session_state.get(APP_THEME_KEY, "dark")
    if isinstance(raw, str) and raw.strip().lower() == "light":
        return "light"
    return "dark"


def render_sidebar_theme_toggle() -> AppThemeName:
    """Dark/Light control pinned to the bottom of the left sidebar."""
    if _TOGGLE_KEY not in st.session_state:
        st.session_state[_TOGGLE_KEY] = (
            "Light" if get_app_theme() == "light" else "Dark"
        )
    choice = st.sidebar.radio(
        "Mode",
        options=["Dark", "Light"],
        horizontal=True,
        key=_TOGGLE_KEY,
        help="Applies to the whole dashboard and case-study charts.",
    )
    mode: AppThemeName = "light" if choice == "Light" else "dark"
    st.session_state[APP_THEME_KEY] = mode
    return mode


def apply_app_theme_css(mode: AppThemeName | None = None) -> None:
    """Force page/sidebar surfaces to the selected light or dark palette."""
    active = mode or get_app_theme()
    theme = resolve_theme(active)
    secondary = _SECONDARY[active]
    border = _BORDER[active]
    st.html(
        f"""
<style>
  :root {{
    --st-background-color: {theme.figure};
    --st-secondary-background-color: {secondary};
    --st-text-color: {theme.ink};
    --sg-chart-bg: {theme.figure};
    --sg-chart-panel: {theme.panel};
    --sg-chart-ink: {theme.ink};
  }}

  html, body, .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  [data-testid="stMain"],
  .main {{
    background-color: {theme.figure} !important;
    color: {theme.ink} !important;
  }}

  [data-testid="stSidebar"],
  [data-testid="stSidebar"] > div:first-child,
  [data-testid="stSidebarContent"],
  [data-testid="stSidebarUserContent"] {{
    background-color: {secondary} !important;
  }}

  /* Keep Mode toggle at the bottom of the left sidebar. */
  [data-testid="stSidebarUserContent"] {{
    display: flex;
    flex-direction: column;
    min-height: 100%;
  }}
  .st-key-{_TOGGLE_KEY} {{
    margin-top: auto !important;
    position: sticky;
    bottom: 0;
    padding: 0.85rem 0 0.35rem 0;
    background: {secondary} !important;
    border-top: 1px solid {border};
    z-index: 100;
  }}
</style>
"""
    )
