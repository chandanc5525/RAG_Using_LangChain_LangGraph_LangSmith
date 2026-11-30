"""Listing 11.5: A conversational RAG graph that remembers each thread"""
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

def chat_rag(state: ChatState) -> dict:
    question = state["messages"][-1].content
    history = "\n".join(f"{m.type}: {m.content}"
                        for m in state["messages"][-6:-1])
    docs = retriever.invoke(f"{history}\n{question}")
    answer = answer_chain.invoke({
        "context": build_context(docs),
        "question": f"Conversation so far:\n{history}\n\n"
                    f"Question: {question}"})
    return {"messages": [AIMessage(answer)]}

g = StateGraph(ChatState)
g.add_node("chat_rag", chat_rag)
g.add_edge(START, "chat_rag")
g.add_edge("chat_rag", END)
chat_app = g.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "user-42"}}
for q in ["What is RAG-Sequence?", "How is it trained?"]:
    out = chat_app.invoke(
        {"messages": [HumanMessage(q)]}, config=cfg)
    print(out["messages"][-1].content)
