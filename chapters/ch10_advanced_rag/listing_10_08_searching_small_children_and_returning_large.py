"""Listing 10.8: Searching small children and returning large parents"""
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from rag.models import get_embeddings

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000, chunk_overlap=0)
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400, chunk_overlap=50)

parents = parent_splitter.split_documents(docs)
children = []
for i, p in enumerate(parents):
    for child in child_splitter.split_documents([p]):
        child.metadata["parent_id"] = i
        children.append(child)

child_store = FAISS.from_documents(children, get_embeddings())

def parent_retrieve(question: str, k_children: int = 8,
                    max_parents: int = 3) -> list[Document]:
    hits = child_store.similarity_search(question, k=k_children)
    ids = list(dict.fromkeys(h.metadata["parent_id"]
                             for h in hits))
    return [parents[i] for i in ids[:max_parents]]
