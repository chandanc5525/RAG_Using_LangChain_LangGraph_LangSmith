"""Listing 4.1: Creating and inspecting a `Document`"""
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain standardises text into Documents.",
    metadata={
        "source": "notes/intro.txt",
        "author": "Chandan Chaudhari",
        "doc_type": "note",
        "year": 2026,
    },
    id="note-001",
)

print(doc.page_content)
print(doc.metadata["source"], doc.metadata["year"])
