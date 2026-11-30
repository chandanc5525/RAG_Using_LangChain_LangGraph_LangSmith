"""Listing 12.2: Naming, tagging and annotating a traced run"""
from dotenv import load_dotenv

load_dotenv()

from rag.chains import make_rag_chain
from rag.retrieval import get_retriever
from rag.vectorstore import get_vectorstore

rag_chain = make_rag_chain(get_retriever(get_vectorstore()))

answer = rag_chain.invoke(
    "What is RAG-Token?",
    config={
        "run_name": "rag-answer",
        "tags": ["local", "qwen3", "similarity"],
        "metadata": {"model": "qwen3:1.7b", "top_k": 4,
                     "chunk_size": 1000, "app_version": "1.0"},
    },
)
