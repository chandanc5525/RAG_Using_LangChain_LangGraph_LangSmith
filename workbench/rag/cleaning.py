"""Text cleaning and metadata enrichment (Chapter 1)."""
import hashlib
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def enrich(doc: Document, doc_type: str) -> Document:
    path = Path(doc.metadata.get("source", "unknown"))
    content = clean_text(doc.page_content)
    meta = {
        **doc.metadata,
        "file_name": path.name,
        "doc_type": doc_type,
        "checksum": hashlib.sha256(
            content.encode("utf-8")).hexdigest()[:16],
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    return Document(page_content=content, metadata=meta)
