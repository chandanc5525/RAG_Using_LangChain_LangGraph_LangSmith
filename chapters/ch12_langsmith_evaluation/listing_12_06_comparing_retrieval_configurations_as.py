"""Listing 12.6: Comparing retrieval configurations as experiments"""
from langsmith import evaluate

from rag.chains import make_rag_with_sources
from rag.vectorstore import get_vectorstore

store = get_vectorstore()

def make_target(search_type: str, k: int):
    chain = make_rag_with_sources(store.as_retriever(
        search_type=search_type, search_kwargs={"k": k}))

    def target(inputs: dict) -> dict:
        out = chain.invoke(inputs["question"])
        return {"answer": out["answer"],
                "pages": [d.metadata.get("page", -1) + 1
                          for d in out["docs"]]}
    return target

for search_type, k in [("similarity", 4), ("mmr", 4),
                       ("similarity", 8)]:
    evaluate(
        make_target(search_type, k),
        data=DATASET,
        evaluators=[has_citation, abstention_correct,
                    retrieved_expected_page, correctness],
        experiment_prefix=f"{search_type}-k{k}",
        metadata={"search_type": search_type, "k": k,
                  "model": "qwen3:1.7b"},
        max_concurrency=1,
    )
