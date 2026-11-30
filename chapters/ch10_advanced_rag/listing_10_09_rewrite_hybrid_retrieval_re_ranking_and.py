"""Listing 10.9: Rewrite, hybrid retrieval, re-ranking and compression"""
from rag.context import build_context
from rag.prompts import RAG_PROMPT

answer_chain = (RAG_PROMPT | llm | StrOutputParser()
                | RunnableLambda(strip_think))

def advanced_rag(question: str) -> dict:
    query = rewrite.invoke({"input": question})
    candidates = hybrid(query, top_n=20)
    top = compress(question, rerank(question, candidates))
    answer = answer_chain.invoke(
        {"context": build_context(top), "question": question})
    return {"answer": answer, "docs": top}
