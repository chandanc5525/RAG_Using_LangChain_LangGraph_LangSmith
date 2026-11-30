"""Listing 10.4: HyDE combined with the original query"""
hypothesise = llm_chain(
    "Write a short, factual paragraph that could appear in a "
    "research paper and answers the question.")

def hyde(question: str, k: int = 6) -> list[Document]:
    passage = hypothesise.invoke({"input": question})
    by_hypo = store.similarity_search(passage, k=k)
    by_query = store.similarity_search(question, k=k)
    return rrf([by_hypo, by_query])
