"""Sentence-transformer adapter for LangChain (Chapter 3)."""
from langchain_core.embeddings import Embeddings


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str,
                 query_prefix: str = "",
                 doc_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix

    def embed_documents(self, texts: list[str]):
        texts = [self.doc_prefix + t for t in texts]
        return self.model.encode(
            texts, normalize_embeddings=True,
            show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True).tolist()
