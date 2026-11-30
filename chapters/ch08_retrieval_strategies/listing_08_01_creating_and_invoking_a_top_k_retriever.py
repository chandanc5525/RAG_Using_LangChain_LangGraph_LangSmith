"""Listing 8.1: Creating and invoking a top-k retriever"""
from rag.vectorstore import get_vectorstore

store = get_vectorstore()
retriever = store.as_retriever(search_type="similarity",
                               search_kwargs={"k": 4})

docs = retriever.invoke("How is the retriever trained?")
for d in docs:
    print(d.metadata.get("file_name"), d.metadata.get("page"))

batches = retriever.batch(["What is RAG-Token?",
                           "What is RAG-Sequence?"])
print([len(b) for b in batches])
