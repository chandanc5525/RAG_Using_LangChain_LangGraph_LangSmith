"""Listing 7.4: Managing chunks in a persistent ChromaDB collection"""
import chromadb

client = chromadb.PersistentClient(path="vectorstore/chroma")
collection = client.get_or_create_collection(
    name="rag_chunks",
    configuration={"hnsw": {"space": "cosine"}},
    metadata={"embedding_model": "all-MiniLM-L6-v2"},
)

def to_scalar_metadata(meta: dict) -> dict:
    return {k: v for k, v in meta.items()
            if isinstance(v, (str, int, float, bool))}

collection.upsert(
    ids=[c.id for c in chunks],
    documents=[c.page_content for c in chunks],
    embeddings=X.tolist(),
    metadatas=[to_scalar_metadata(c.metadata) for c in chunks],
)
print(collection.count(), "records")

q = model.encode("Which datasets were used?",
                 normalize_embeddings=True).tolist()
result = collection.query(
    query_embeddings=[q],
    n_results=3,
    where={"$and": [{"doc_type": {"$eq": "pdf"}},
                    {"page": {"$gte": 3}}]},
)
for doc_id, dist, meta in zip(result["ids"][0],
                              result["distances"][0],
                              result["metadatas"][0]):
    print(doc_id, f"{dist:.3f}", meta["page"])
