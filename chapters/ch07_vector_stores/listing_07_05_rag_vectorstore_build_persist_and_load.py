"""Listing 7.5: `rag/vectorstore.py`: build, persist and load"""
import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.chunking import split_documents
from rag.ingestion import load_documents
from rag.models import get_embeddings

logger = logging.getLogger(__name__)
INDEX_DIR = Path("vectorstore/faiss_index")

def build_vectorstore(data_dir: str = "data") -> FAISS:
    chunks = split_documents(load_documents(data_dir))
    store = FAISS.from_documents(
        chunks, get_embeddings(), ids=[c.id for c in chunks])
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    logger.info("Indexed %d chunks", len(chunks))
    return store

def get_vectorstore(rebuild: bool = False) -> FAISS:
    if rebuild or not (INDEX_DIR / "index.faiss").exists():
        return build_vectorstore()
    return FAISS.load_local(
        str(INDEX_DIR), get_embeddings(),
        allow_dangerous_deserialization=True,
    )
