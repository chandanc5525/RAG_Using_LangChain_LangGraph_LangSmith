"""Listing 11.3: Routing between document questions and small talk"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate

classify = (ChatPromptTemplate.from_messages([
    ("system", "Reply with one word. DOCS if the message asks "
               "about retrieval-augmented generation or the "
               "indexed documents; CHAT otherwise."),
    ("human", "{question} /no_think"),
]) | llm | StrOutputParser() | RunnableLambda(strip_think))

class RouteState(RAGState, total=False):
    route: str

def classify_node(state: RouteState) -> dict:
    label = classify.invoke({"question": state["question"]})
    return {"route": "docs" if "DOCS" in label.upper()
            else "chat"}

def chat_node(state: RouteState) -> dict:
    reply = llm.invoke(state["question"] + " /no_think")
    return {"answer": strip_think(reply.content)}

def route(state: RouteState) -> Literal["retrieve", "chat"]:
    return "retrieve" if state["route"] == "docs" else "chat"

g = StateGraph(RouteState)
g.add_node("classify", classify_node)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_node("chat", chat_node)
g.add_edge(START, "classify")
g.add_conditional_edges(
    "classify", route,
    {"retrieve": "retrieve", "chat": "chat"})
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
g.add_edge("chat", END)
router_app = g.compile()
