"""Listing 6.1: Encoding sentences and comparing them"""
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
print(model.get_sentence_embedding_dimension(),
      model.max_seq_length)

sentences = [
    "Grounding generation in retrieved evidence "
    "reduces hallucination.",
    "How does the model avoid making things up?",
    "The football match ended in a draw.",
]
emb = model.encode(sentences, normalize_embeddings=True)
print(emb.shape)
print(util.cos_sim(emb, emb).round(decimals=2))
