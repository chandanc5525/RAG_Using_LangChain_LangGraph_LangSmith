"""Listing 10.10: Comparing retrieval pipelines on the evaluation set"""
from rag.evaluation import evaluate

pipelines = {
    "dense":       dense,
    "hybrid":      RunnableLambda(hybrid),
    "multi-query": RunnableLambda(multi_query),
    "hyde":        RunnableLambda(hyde),
    "hybrid+rr":   RunnableLambda(
        lambda q: rerank(q, hybrid(q, top_n=20))),
}
for name, p in pipelines.items():
    hit, mrr = evaluate(p)
    print(f"{name:12s} hit@4={hit:.2f} MRR={mrr:.2f}")
