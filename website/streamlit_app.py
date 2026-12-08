"""Serve the Detonation Chamber showcase website through Streamlit.

Local:            streamlit run website/streamlit_app.py
Streamlit Cloud:  set "Main file path" to website/streamlit_app.py

The page is static HTML/CSS/JS; it reads no dataset and runs no models.
"""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Detonation Chamber — Behavioral Malware Classification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Remove Streamlit's own chrome and padding so the site fills the window.
st.markdown(
    """
    <style>
      header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
      [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
      html, body, .stApp, [data-testid="stAppViewContainer"] { background: #0b0c10 !important; }
      .block-container, [data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: 100% !important; }
      [data-testid="stVerticalBlock"] { gap: 0 !important; }
      iframe { display: block; border: 0; height: 100vh !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def build_page() -> str:
    html = (HERE / "index.html").read_text(encoding="utf-8")
    css = (HERE / "styles.css").read_text(encoding="utf-8")
    js = (HERE / "app.js").read_text(encoding="utf-8")
    # The component renders as an inline document, so inline the assets.
    html = html.replace('<link rel="stylesheet" href="styles.css">', f"<style>{css}</style>")
    html = html.replace('<script src="app.js"></script>', f"<script>{js}</script>")
    return html


components.html(build_page(), height=900, scrolling=True)
