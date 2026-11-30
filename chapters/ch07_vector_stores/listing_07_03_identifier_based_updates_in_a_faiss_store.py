"""Listing 7.3: Identifier-based updates in a FAISS store"""
from langchain_core.documents import Document

new = Document(
    page_content="RAG systems should cite their sources.",
    metadata={"source": "notes/policy.txt", "doc_type": "text"},
)
store.add_documents([new], ids=["policy-001"])

store.delete(ids=["policy-001"])
print(store.index.ntotal)
