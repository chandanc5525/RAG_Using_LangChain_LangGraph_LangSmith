"""Hit rate and MRR for retrievers (Chapter 5)."""

EVAL = [
    ("What is the retrieval component of RAG based on?", {3}),
    ("What is RAG-Sequence?", {2, 3}),
    ("Which open-domain QA datasets are used?", {5, 6}),
]


def evaluate(retriever, k: int = 4, eval_set=EVAL):
    hits, rr = 0, 0.0
    for question, relevant in eval_set:
        pages = [d.metadata.get("page", -1) + 1
                 for d in retriever.invoke(question)][:k]
        ranks = [i + 1 for i, p in enumerate(pages)
                 if p in relevant]
        hits += bool(ranks)
        rr += 1 / ranks[0] if ranks else 0
    n = len(eval_set)
    return hits / n, rr / n
