"""Listing 9.1: `rag/prompts.py`: the grounded-answer prompt"""
from langchain_core.prompts import ChatPromptTemplate

ABSTAIN = "I don't know based on the provided documents."

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the context below.\n"
     "Rules:\n"
     "1. Use only facts stated in the context.\n"
     "2. Cite each fact as [source, p. N] using the labels.\n"
     f"3. If the context lacks the answer, reply: {ABSTAIN}\n"
     "4. Answer in at most five sentences.\n\n"
     "Context:\n{context}"),
    ("human", "{question} /no_think"),
])
