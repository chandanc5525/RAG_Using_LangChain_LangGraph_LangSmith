"""Listing 6.7: `rag/models.py`: configurable embedding factory"""
import os

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from rag.st_embeddings import SentenceTransformerEmbeddings

load_dotenv()

def get_embeddings() -> Embeddings:
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    name = os.getenv("EMBEDDING_MODEL",
                     "sentence-transformers/all-MiniLM-L6-v2")
    if provider == "ollama":
        return OpenAIEmbeddings(
            base_url=os.getenv("BASE_URL"),
            api_key=os.getenv("API_KEY"),
            model=name,
            check_embedding_ctx_length=False,
        )
    if provider == "huggingface":
        return SentenceTransformerEmbeddings(name)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {provider!r}")
