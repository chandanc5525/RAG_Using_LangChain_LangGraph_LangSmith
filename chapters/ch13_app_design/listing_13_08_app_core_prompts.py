"""Listing 13.8: `app/core/prompts.py`"""
"""Prompt templates used by the assistant."""
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

ABSTAIN = "I don't know based on the provided documents."

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are AskMyDocs, an assistant that answers questions "
     "using ONLY the context below.\n"
     "Rules:\n"
     "1. Use only facts stated in the context.\n"
     "2. Cite each fact as [file, p. N] using the labels.\n"
     f"3. If the context lacks the answer, reply: {ABSTAIN}\n"
     "4. Answer in at most six sentences.\n\n"
     "Context:\n{context}"),
    ("human", "{question} /no_think"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's last question as a standalone "
     "question, using the conversation for context. "
     "Output only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question} /no_think"),
])
