"""Listing 6.5: Using an Ollama embedding model with task prefixes"""
import os

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

load_dotenv()
base = OpenAIEmbeddings(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    model="nomic-embed-text",
    check_embedding_ctx_length=False,
)

class NomicEmbeddings(Embeddings):
    """Adds the task prefixes nomic-embed-text expects."""
    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts):
        return self.inner.embed_documents(
            ["search_document: " + t for t in texts])

    def embed_query(self, text):
        return self.inner.embed_query("search_query: " + text)

nomic = NomicEmbeddings(base)
print(len(nomic.embed_query("What is RAG?")))
