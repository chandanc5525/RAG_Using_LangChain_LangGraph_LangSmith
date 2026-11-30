"""Listing 15.3: `frontend/streamlit_app.py` (part 3): the conversation"""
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
