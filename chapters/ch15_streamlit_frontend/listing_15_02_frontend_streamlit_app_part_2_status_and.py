"""Listing 15.2: `frontend/streamlit_app.py` (part 2): status and document management"""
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
