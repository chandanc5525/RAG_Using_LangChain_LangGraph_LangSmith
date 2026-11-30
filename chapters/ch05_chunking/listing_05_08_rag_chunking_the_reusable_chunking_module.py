"""Listing 5.8: `rag/chunking.py`: the reusable chunking module"""
import hashlib
import logging

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)

def split_documents(docs: list[Document],
                    chunk_size: int = 1000,
                    chunk_overlap: int = 200) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for c in chunks:
        key = (f'{c.metadata.get("source")}|'
               f'{c.metadata.get("page")}|'
               f'{c.metadata["start_index"]}')
        c.metadata["chunk_id"] = hashlib.md5(
            key.encode()).hexdigest()[:12]
        c.id = c.metadata["chunk_id"]
    logger.info("Split %d documents into %d chunks",
                len(docs), len(chunks))
    return chunks
