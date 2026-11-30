"""Load PDF, text and Markdown files into clean Documents."""
import re
import unicodedata
from pathlib import Path

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

SUPPORTED = {".pdf", ".txt", ".md"}
MIN_CHARS = 30


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path) -> list[Document]:
    """One Document per PDF page, or one per text file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw = PyMuPDFLoader(str(path)).load()
    elif suffix in {".txt", ".md"}:
        raw = TextLoader(str(path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    docs = []
    for d in raw:
        text = clean_text(d.page_content)
        if len(text) < MIN_CHARS:
            continue
        docs.append(Document(page_content=text, metadata={
            "source": str(path),
            "file_name": path.name,
            "page": d.metadata.get("page"),
            "doc_type": suffix.lstrip("."),
        }))
    return docs
