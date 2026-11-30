"""Listing 12.8: Evaluating the Corrective RAG graph"""
from rag.graphs import crag_app

def crag_target(inputs: dict) -> dict:
    state = crag_app.invoke({"question": inputs["question"]},
                            config={"recursion_limit": 20})
    return {"answer": state["answer"],
            "pages": [d.metadata.get("page", -1) + 1
                      for d in state.get("documents", [])]}

evaluate(crag_target, data=DATASET,
         evaluators=[has_citation, abstention_correct,
                     retrieved_expected_page, correctness],
         experiment_prefix="crag", max_concurrency=1)
