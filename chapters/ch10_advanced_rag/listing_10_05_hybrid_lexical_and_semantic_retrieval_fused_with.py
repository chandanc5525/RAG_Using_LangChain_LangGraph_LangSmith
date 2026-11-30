"""Listing 10.5: Hybrid lexical and semantic retrieval fused with RRF"""
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(chunks, k=8)
dense = store.as_retriever(search_kwargs={"k": 8})

def hybrid(question: str, top_n: int = 4) -> list[Document]:
    return rrf([bm25.invoke(question), dense.invoke(question)],
               top_n=top_n)

for d in hybrid("DPR BART-large Natural Questions"):
    print(d.metadata.get("page"), d.page_content[:70])
