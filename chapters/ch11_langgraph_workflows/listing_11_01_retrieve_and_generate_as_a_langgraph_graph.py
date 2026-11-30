"""Listing 11.1: Retrieve-and-generate as a LangGraph graph"""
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

print(app.invoke({"question": "What is RAG-Token?"})["answer"])
