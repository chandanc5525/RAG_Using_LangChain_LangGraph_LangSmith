"""Split Documents into overlapping chunks with stable ids."""
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)


def split_documents(docs: list[Document], chunk_size: int,
                    chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for c in chunks:
        key = (f'{c.metadata["file_name"]}|'
               f'{c.metadata.get("page")}|'
               f'{c.metadata["start_index"]}')
        c.id = hashlib.md5(key.encode()).hexdigest()[:16]
        c.metadata["chunk_id"] = c.id
    return chunks
