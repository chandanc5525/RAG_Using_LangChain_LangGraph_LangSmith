"""Listing 8.7: Hit rate and MRR for several retrievers"""
EVAL = [
    ("What is the retrieval component of RAG based on?", {3}),
    ("What is RAG-Sequence?", {2, 3}),
    ("Which open-domain QA datasets are used?", {5, 6}),
]

def evaluate(retriever, k: int = 4):
    hits, rr = 0, 0.0
    for question, relevant in EVAL:
        pages = [d.metadata.get("page", -1) + 1
                 for d in retriever.invoke(question)][:k]
        ranks = [i + 1 for i, p in enumerate(pages)
                 if p in relevant]
        hits += bool(ranks)
        rr += 1 / ranks[0] if ranks else 0
    n = len(EVAL)
    return hits / n, rr / n

for name, r in {"sim k=4": sim, "mmr k=4": mmr,
                "pdf filter": pdf_only}.items():
    hit, mrr = evaluate(r)
    print(f"{name:10s} hit@4={hit:.2f}  MRR={mrr:.2f}")
