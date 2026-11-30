"""Listing 10.7: Keeping only the sentences relevant to the query"""
import re

import numpy as np
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("all-MiniLM-L6-v2")

def compress(question: str, docs_: list[Document],
             threshold: float = 0.35) -> list[Document]:
    q = encoder.encode(question, normalize_embeddings=True)
    out = []
    for d in docs_:
        sents = re.split(r"(?<=[.!?])\s+", d.page_content)
        emb = encoder.encode(sents, normalize_embeddings=True)
        keep = [s for s, e in zip(sents, emb)
                if float(np.dot(e, q)) >= threshold]
        if keep:
            out.append(Document(page_content=" ".join(keep),
                                metadata=d.metadata))
    return out
