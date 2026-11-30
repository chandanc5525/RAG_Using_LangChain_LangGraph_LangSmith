"""Listing 7.1: Exact and HNSW indexes in FAISS"""
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import split_documents
from rag.ingestion import load_documents

chunks = split_documents(load_documents("data"))
model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode([c.page_content for c in chunks],
                 normalize_embeddings=True).astype("float32")
d = X.shape[1]

flat = faiss.IndexFlatIP(d)
flat.add(X)

hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 200
hnsw.add(X)
hnsw.hnsw.efSearch = 64

queries = model.encode(
    ["What is retrieval-augmented generation?",
     "Which datasets were used?",
     "How is the retriever trained?"],
    normalize_embeddings=True).astype("float32")

k = 5
_, exact_ids = flat.search(queries, k)
t0 = time.perf_counter()
_, approx_ids = hnsw.search(queries, k)
elapsed_ms = (time.perf_counter() - t0) * 1000

recall = np.mean([len(set(a) & set(e)) / k
                  for a, e in zip(approx_ids, exact_ids)])
print(f"HNSW recall@{k} = {recall:.2f}, {elapsed_ms:.2f} ms")
