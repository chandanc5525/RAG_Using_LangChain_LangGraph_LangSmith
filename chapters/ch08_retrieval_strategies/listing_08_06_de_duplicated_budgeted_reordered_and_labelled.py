"""Listing 8.6: De-duplicated, budgeted, reordered and labelled context"""
from langchain_core.documents import Document

def label(d: Document) -> str:
    name = d.metadata.get("file_name") or d.metadata.get(
        "source", "unknown")
    page = d.metadata.get("page")
    return f"{name}, p. {page + 1}" if isinstance(page, int) \
        else name

def reorder(docs: list[Document]) -> list[Document]:
    """Best results at both ends, weakest in the middle."""
    front, back = [], []
    for i, d in enumerate(docs):
        (front if i % 2 == 0 else back).append(d)
    return front + back[::-1]

def build_context(docs: list[Document],
                  max_chars: int = 6000) -> str:
    seen, kept, used = set(), [], 0
    for d in docs:
        key = d.metadata.get("chunk_id") or hash(d.page_content)
        size = len(d.page_content)
        if key in seen or used + size > max_chars:
            continue
        seen.add(key)
        kept.append(d)
        used += size
    return "\n\n---\n\n".join(
        f"[{label(d)}]\n{d.page_content}"
        for d in reorder(kept))
