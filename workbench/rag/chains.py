"""RAG chains in LCEL (Chapter 6)."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from rag.context import build_context
from rag.llm import get_llm, strip_think
from rag.prompts import RAG_PROMPT


def make_rag_chain(retriever):
    return (
        {"context": retriever | RunnableLambda(build_context),
         "question": RunnablePassthrough()}
        | RAG_PROMPT | get_llm() | StrOutputParser()
        | RunnableLambda(strip_think)
    )


def make_rag_with_sources(retriever):
    answer_step = (
        RunnableLambda(lambda x: {
            "context": build_context(x["docs"]),
            "question": x["question"],
        })
        | RAG_PROMPT | get_llm() | StrOutputParser()
        | RunnableLambda(strip_think)
    )
    return RunnableParallel(
        docs=retriever, question=RunnablePassthrough(),
    ).assign(answer=answer_step)
