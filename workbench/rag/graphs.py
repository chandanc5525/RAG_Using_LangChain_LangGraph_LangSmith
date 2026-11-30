"""LangGraph workflows (Chapter 11), collected from the chapter listings."""

from typing import TypedDict

from langchain_core.documents import Document

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnableLambda

from langgraph.graph import END, START, StateGraph

from rag.context import build_context

from rag.llm import get_llm, strip_think

from rag.prompts import ABSTAIN, RAG_PROMPT

from rag.vectorstore import get_vectorstore

retriever = get_vectorstore().as_retriever(
    search_kwargs={"k": 4})

llm = get_llm(temperature=0)

answer_chain = (RAG_PROMPT | llm | StrOutputParser()
                | RunnableLambda(strip_think))

class RAGState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str

def retrieve(state: RAGState) -> dict:
    return {"documents": retriever.invoke(state["question"])}

def generate(state: RAGState) -> dict:
    context = build_context(state["documents"])
    return {"answer": answer_chain.invoke(
        {"context": context, "question": state["question"]})}

graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve)

graph.add_node("generate", generate)

graph.add_edge(START, "retrieve")

graph.add_edge("retrieve", "generate")

graph.add_edge("generate", END)

app = graph.compile()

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

def yes_no(system: str):
    prompt = ChatPromptTemplate.from_messages(
        [("system",
          system + " Reply with one word: YES or NO."),
         ("human", "{input} /no_think")])
    chain = (prompt | llm | StrOutputParser()
             | RunnableLambda(strip_think))
    return lambda text: chain.invoke(
        {"input": text}).strip().upper().startswith("YES")

is_relevant = yes_no("Does the DOCUMENT help answer the "
                     "QUESTION?")

is_grounded = yes_no("Is every claim in the ANSWER supported "
                     "by the DOCUMENTS?")

rewrite = (ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question as a better search query "
               "for a research paper. Output only the query."),
    ("human", "{question} /no_think"),
]) | llm | StrOutputParser() | RunnableLambda(strip_think))

MAX_ATTEMPTS, MAX_GENERATIONS = 2, 2

class CRAGState(TypedDict, total=False):
    question: str
    query: str
    documents: list[Document]
    answer: str
    attempts: int
    generations: int

def c_retrieve(state: CRAGState) -> dict:
    query = state.get("query") or state["question"]
    return {"documents": retriever.invoke(query),
            "attempts": state.get("attempts", 0) + 1}

def grade(state: CRAGState) -> dict:
    keep = [d for d in state["documents"] if is_relevant(
        f"QUESTION: {state['question']}\n\n"
        f"DOCUMENT: {d.page_content[:1500]}")]
    return {"documents": keep}

def c_rewrite(state: CRAGState) -> dict:
    return {"query": rewrite.invoke(
        {"question": state["question"]})}

def c_generate(state: CRAGState) -> dict:
    if not state["documents"]:
        return {"answer": ABSTAIN,
                "generations": MAX_GENERATIONS}
    n = state.get("generations", 0)
    question = state["question"]
    if n > 0:
        question += (" Use only sentences that are directly "
                     "supported by the context.")
    out = generate({**state, "question": question})
    return {**out, "generations": n + 1}

def after_grade(state: CRAGState) -> str:
    if state["documents"] or state["attempts"] >= MAX_ATTEMPTS:
        return "generate"
    return "rewrite"

def after_generate(state: CRAGState) -> str:
    if state["answer"] == ABSTAIN:
        return "end"
    grounded = is_grounded(
        f"DOCUMENTS:\n{build_context(state['documents'])}\n\n"
        f"ANSWER:\n{state['answer']}")
    if grounded or state["generations"] >= MAX_GENERATIONS:
        return "end"
    return "generate"

g = StateGraph(CRAGState)

for name, fn in [("retrieve", c_retrieve),
                 ("grade", grade),
                 ("rewrite", c_rewrite),
                 ("generate", c_generate)]:
    g.add_node(name, fn)

g.add_edge(START, "retrieve")

g.add_edge("retrieve", "grade")

g.add_conditional_edges("grade", after_grade,
                        {"generate": "generate",
                         "rewrite": "rewrite"})

g.add_edge("rewrite", "retrieve")

g.add_conditional_edges("generate", after_generate,
                        {"end": END, "generate": "generate"})

crag_app = g.compile()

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
