"""Listing 7.2: Building, querying, filtering and persisting a FAISS store"""
from langchain_community.vectorstores import FAISS

from rag.models import get_embeddings

embeddings = get_embeddings()
store = FAISS.from_documents(chunks, embeddings,
                             ids=[c.id for c in chunks])
print(store.index.ntotal, "vectors")

query = "How does RAG combine parametric and "\
        "non-parametric memory?"
for doc, dist in store.similarity_search_with_score(query, k=3):
    print(f"{dist:.3f}", doc.metadata.get("page"),
          doc.page_content[:70])

text_only = store.similarity_search(
    query, k=2, filter={"doc_type": "text"}, fetch_k=40)

store.save_local("vectorstore/faiss_index")
reloaded = FAISS.load_local(
    "vectorstore/faiss_index", embeddings,
    allow_dangerous_deserialization=True,
)
