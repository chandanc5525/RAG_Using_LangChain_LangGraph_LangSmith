"""Listing 5.6: A percentile-threshold semantic chunker"""
import re

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_chunks(doc: Document, percentile: float = 90,
                    max_chars: int = 1500) -> list[Document]:
    sentences = [s.strip() for s in
                 re.split(r"(?<=[.!?])\s+", doc.page_content)
                 if s.strip()]
    if len(sentences) < 3:
        return [doc]
    emb = model.encode(sentences, normalize_embeddings=True)
    dist = 1 - np.sum(emb[:-1] * emb[1:], axis=1)
    threshold = np.percentile(dist, percentile)

    chunks, current = [], [sentences[0]]
    for sentence, d in zip(sentences[1:], dist):
        too_long = len(" ".join(current)) > max_chars
        if d > threshold or too_long:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    chunks.append(" ".join(current))
    return [Document(page_content=c,
                     metadata=dict(doc.metadata))
            for c in chunks]
