"""Listing 10.6: Retrieve-then-rerank with a cross-encoder"""
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question: str, candidates: list[Document],
           top_n: int = 4) -> list[Document]:
    pairs = [(question, d.page_content) for d in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, candidates),
                    key=lambda x: float(x[0]), reverse=True)
    for s, d in ranked:
        d.metadata["rerank_score"] = float(s)
    return [d for _, d in ranked[:top_n]]

candidates = hybrid("How is the retriever trained?", top_n=20)
best = rerank("How is the retriever trained?", candidates)
