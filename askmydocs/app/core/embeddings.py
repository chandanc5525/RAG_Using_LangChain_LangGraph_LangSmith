"""Create the embedding model chosen in .env."""
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


class SentenceTransformerEmbeddings(Embeddings):
    """Runs a sentence-transformers model on this computer."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]):
        return self.model.encode(
            texts, normalize_embeddings=True,
            show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(
            text, normalize_embeddings=True).tolist()


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "ollama":
        return OpenAIEmbeddings(
            base_url=settings.base_url,
            api_key=settings.api_key,
            model=settings.embedding_model,
            check_embedding_ctx_length=False,
        )
    if settings.embedding_provider == "huggingface":
        return SentenceTransformerEmbeddings(
            settings.embedding_model)
    raise ValueError("EMBEDDING_PROVIDER must be "
                     "'huggingface' or 'ollama'")
