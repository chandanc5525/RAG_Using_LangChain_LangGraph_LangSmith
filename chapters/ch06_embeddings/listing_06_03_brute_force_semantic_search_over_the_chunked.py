"""Listing 6.3: Brute-force semantic search over the chunked corpus"""
import numpy as np

from rag.chunking import split_documents
from rag.ingestion import load_documents

chunks = split_documents(load_documents("data"),
                         chunk_size=800, chunk_overlap=120)
texts = [c.page_content for c in chunks]
matrix = model.encode(texts, batch_size=64,
                      normalize_embeddings=True)

def search(query: str, k: int = 3):
    q = model.encode(query, normalize_embeddings=True)
    scores = matrix @ q
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in top]

for score, c in search("Which datasets were used?"):
    print(f"{score:.3f}", c.metadata.get("page"),
          c.page_content[:80])
