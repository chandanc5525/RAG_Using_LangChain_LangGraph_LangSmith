"""Listing 8.8: `rag/retrieval.py`: configurable retriever factory"""
import os

from langchain_core.vectorstores import VectorStore

def get_retriever(store: VectorStore):
    mode = os.getenv("SEARCH_TYPE", "similarity")
    k = int(os.getenv("TOP_K", "4"))
    if mode == "mmr":
        return store.as_retriever(search_type="mmr",
            search_kwargs={"k": k, "fetch_k": 5 * k,
                           "lambda_mult": 0.6})
    if mode == "threshold":
        return store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": float(
                os.getenv("SCORE_THRESHOLD", "0.45"))})
    return store.as_retriever(search_kwargs={"k": k})
