"""Listing 9.2: A complete RAG chain in LCEL"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)

from rag.context import build_context
from rag.llm import get_llm, strip_think
from rag.prompts import RAG_PROMPT
from rag.retrieval import get_retriever
from rag.vectorstore import get_vectorstore

retriever = get_retriever(get_vectorstore())

rag_chain = (
    {
        "context": retriever | RunnableLambda(build_context),
        "question": RunnablePassthrough(),
    }
    | RAG_PROMPT
    | get_llm()
    | StrOutputParser()
    | RunnableLambda(strip_think)
)

print(rag_chain.invoke(
    "How does RAG combine parametric and non-parametric "
    "memory?"))
