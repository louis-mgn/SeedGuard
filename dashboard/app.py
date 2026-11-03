import streamlit as st

st.set_page_config(page_title="SeedGuard", page_icon="🌱")

pages = [
    st.Page("pages/results.py", title="Results"),
]
st.navigation(pages).run()
