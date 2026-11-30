"""Listing 12.3: Instrumenting custom functions with `@traceable`"""
from langsmith import traceable

from rag.advanced import (answer_chain, build_context, compress,
                          hybrid, rerank, rewrite)

traced_hybrid = traceable(run_type="retriever",
                          name="hybrid_search")(hybrid)
traced_rerank = traceable(run_type="retriever",
                          name="cross_encoder_rerank")(rerank)

@traceable(name="advanced_rag", tags=["advanced"])
def advanced_rag(question: str) -> dict:
    query = rewrite.invoke({"input": question})
    candidates = traced_hybrid(query, top_n=20)
    reranked = traced_rerank(question, candidates)
    top = compress(question, reranked)
    answer = answer_chain.invoke(
        {"context": build_context(top), "question": question})
    return {"answer": answer,
            "pages": [d.metadata.get("page", -1) + 1
                      for d in top]}

advanced_rag("How is the retriever trained?")
