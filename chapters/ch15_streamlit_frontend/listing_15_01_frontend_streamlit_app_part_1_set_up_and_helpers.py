"""Listing 15.1: `frontend/streamlit_app.py` (part 1): set-up and helpers"""
"""AskMyDocs chat interface.
Run: streamlit run frontend/streamlit_app.py"""
import json
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AskMyDocs",
                   page_icon=":page_facing_up:")


def api(method: str, path: str, **kwargs) -> requests.Response:
    response = requests.request(method, f"{API_URL}{path}",
                                timeout=300, **kwargs)
    response.raise_for_status()
    return response


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f", page {s['page']}" if s["page"] else ""
            st.markdown(f"**{s['file_name']}**{page}")
            st.caption(s["snippet"] + " ...")
