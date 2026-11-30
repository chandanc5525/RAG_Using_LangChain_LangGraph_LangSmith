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


with st.sidebar:
    st.header("AskMyDocs")
    try:
        health = api("GET", "/health").json()
        if health["llm_reachable"]:
            st.success(f"Model: {health['model']}")
        else:
            st.warning("API is up, but Ollama is unreachable.")
    except requests.RequestException:
        st.error(f"Cannot reach the API at {API_URL}.")
        st.stop()

    st.subheader("Add documents")
    files = st.file_uploader("PDF, TXT or MD",
                             type=["pdf", "txt", "md"],
                             accept_multiple_files=True)
    if files and st.button("Add to knowledge base"):
        for f in files:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    info = api("POST", "/documents", files={
                        "file": (f.name, f.getvalue())}).json()
                    st.toast(f"{info['file_name']}: "
                             f"{info['chunks']} chunks")
                except requests.HTTPError as e:
                    st.error(e.response.json()["detail"])

    st.subheader("Knowledge base")
    for doc in api("GET", "/documents").json():
        col1, col2 = st.columns([4, 1])
        col1.write(f"{doc['file_name']} ({doc['chunks']})")
        if col2.button("Delete", key=f"del-{doc['file_name']}"):
            api("DELETE", f"/documents/{doc['file_name']}")
            st.rerun()

    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Chat with your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

if question := st.chat_input("Ask a question"):
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages]
    st.session_state.messages.append(
        {"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources: list[dict] = []

        def tokens():
            payload = {"question": question, "history": history}
            with requests.post(f"{API_URL}/ask/stream",
                               json=payload, stream=True,
                               timeout=300) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event["type"] == "sources":
                        sources.extend(event["sources"])
                    elif event["type"] == "token":
                        yield event["content"]

        answer = st.write_stream(tokens())
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer,
         "sources": sources})
