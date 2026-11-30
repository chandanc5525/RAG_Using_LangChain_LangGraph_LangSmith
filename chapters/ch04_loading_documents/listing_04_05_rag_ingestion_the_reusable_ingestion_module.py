"""Listing 4.5: `rag/ingestion.py`: the reusable ingestion module"""
import logging
from collections.abc import Iterator
from pathlib import Path

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from rag.cleaning import enrich

logger = logging.getLogger(__name__)
MIN_CHARS = 50

LOADERS = {
    ".pdf": (lambda p: PyMuPDFLoader(str(p)), "pdf"),
    ".txt": (lambda p: TextLoader(str(p), encoding="utf-8"),
             "text"),
}

def iter_documents(data_dir: str) -> Iterator[Document]:
    for path in sorted(Path(data_dir).rglob("*")):
        entry = LOADERS.get(path.suffix.lower())
        if entry is None:
            continue
        make_loader, doc_type = entry
        try:
            for raw in make_loader(path).lazy_load():
                doc = enrich(raw, doc_type)
                if len(doc.page_content) >= MIN_CHARS:
                    yield doc
        except Exception:
            logger.exception("Failed to load %s", path)

def load_documents(data_dir: str = "data") -> list[Document]:
    docs = list(iter_documents(data_dir))
    if not docs:
        raise FileNotFoundError(f"No documents in {data_dir}")
    logger.info("Loaded %d documents", len(docs))
    return docs
