"""Listing 10.11: An LLM-as-judge faithfulness metric"""
judge = llm_chain(
    "You are a strict grader. Reply with exactly one word: "
    "YES if every claim in the ANSWER is supported by the "
    "CONTEXT, otherwise NO.")

def faithful(context: str, answer: str) -> bool:
    verdict = judge.invoke({"input":
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"})
    return verdict.strip().upper().startswith("YES")

questions = ["What is RAG-Sequence?",
             "Which retriever does RAG use?"]
scores = []
for q in questions:
    out = advanced_rag(q)
    scores.append(faithful(build_context(out["docs"]),
                           out["answer"]))
print(f"faithfulness = {sum(scores) / len(scores):.2f}")
