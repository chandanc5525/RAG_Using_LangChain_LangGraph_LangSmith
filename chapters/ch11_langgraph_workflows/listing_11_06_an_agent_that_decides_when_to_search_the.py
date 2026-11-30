"""Listing 11.6: An agent that decides when to search the documents"""
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def search_documents(query: str) -> str:
    """Search the indexed research documents. Use for any
    question about retrieval-augmented generation."""
    return build_context(retriever.invoke(query))

agent = create_agent(
    model=llm,
    tools=[search_documents],
    system_prompt=(
        "You are a research assistant. Use search_documents "
        "for questions about the documents, cite sources as "
        "[source, p. N], and say when you do not know. "
        "/no_think"),
)

out = agent.invoke({"messages": [
    {"role": "user",
     "content": "Compare RAG-Sequence and RAG-Token."}]})
for m in out["messages"]:
    print(m.type, "->", strip_think(str(m.content))[:100])
