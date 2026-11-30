"""Listing 8.2: Inspecting relevance scores and applying a threshold"""
for q in ["How does RAG reduce hallucination?",
          "What is the capital of Australia?"]:
    scored = store.similarity_search_with_relevance_scores(
        q, k=3)
    print(q, [round(s, 3) for _, s in scored])

strict = store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 4, "score_threshold": 0.45},
)
print(len(strict.invoke("What is the capital of Australia?")))
