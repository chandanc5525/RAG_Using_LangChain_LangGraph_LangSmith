"""Listing 10.3: Multi-query expansion and reciprocal rank fusion"""
from langchain_core.documents import Document

def rrf(ranked_lists: list[list[Document]], c: int = 60,
        top_n: int = 4) -> list[Document]:
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for docs_ in ranked_lists:
        for rank, d in enumerate(docs_, start=1):
            key = d.metadata.get("chunk_id") or d.page_content
            scores[key] = scores.get(key, 0.0) + 1 / (c + rank)
            by_key[key] = d
    best = sorted(scores, key=scores.get, reverse=True)
    return [by_key[k] for k in best[:top_n]]

expand = llm_chain(
    "Write three different search queries that would help "
    "answer the question. One per line, no numbering.")

def multi_query(question: str, k: int = 6) -> list[Document]:
    lines = expand.invoke({"input": question}).splitlines()
    queries = [question] + [l.strip("-* ").strip()
                            for l in lines if l.strip()][:3]
    lists = [store.similarity_search(q, k=k) for q in queries]
    return rrf(lists)
