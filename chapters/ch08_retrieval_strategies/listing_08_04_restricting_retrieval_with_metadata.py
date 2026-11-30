"""Listing 8.4: Restricting retrieval with metadata"""
pdf_only = store.as_retriever(search_kwargs={
    "k": 4,
    "filter": {"doc_type": "pdf"},
    "fetch_k": 50,
})
docs = pdf_only.invoke("Explain the generator component.")
