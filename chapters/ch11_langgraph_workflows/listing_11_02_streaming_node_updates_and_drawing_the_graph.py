"""Listing 11.2: Streaming node updates and drawing the graph"""
for update in app.stream({"question": "What is RAG?"},
                         stream_mode="updates"):
    for node, change in update.items():
        print(f"[{node}] updated: {list(change)}")

print(app.get_graph().draw_mermaid())
