"""Listing 9.3: A chain that returns the answer and its sources"""
from langchain_core.runnables import RunnableParallel

answer_step = (
    RunnableLambda(lambda x: {
        "context": build_context(x["docs"]),
        "question": x["question"],
    })
    | RAG_PROMPT | get_llm() | StrOutputParser()
    | RunnableLambda(strip_think)
)

rag_with_sources = RunnableParallel(
    docs=retriever, question=RunnablePassthrough(),
).assign(answer=answer_step)

result = rag_with_sources.invoke("What is RAG-Token?")
print(result["answer"])
for d in result["docs"]:
    print(" -", d.metadata.get("file_name"),
          "p.", d.metadata.get("page", 0) + 1)
