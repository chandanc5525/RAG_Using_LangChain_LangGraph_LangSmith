"""Turn retrieved chunks into a labelled context string."""
from langchain_core.documents import Document


def label(doc: Document) -> str:
    page = doc.metadata.get("page")
    name = doc.metadata.get("file_name", "unknown")
    return f"{name}, p. {page + 1}" if isinstance(page, int) \
        else name


def build_context(docs: list[Document],
                  max_chars: int = 6000) -> str:
    parts, used = [], 0
    for d in docs:
        if used + len(d.page_content) > max_chars:
            break
        parts.append(f"[{label(d)}]\n{d.page_content}")
        used += len(d.page_content)
    return "\n\n---\n\n".join(parts)


def to_source(doc: Document) -> dict:
    page = doc.metadata.get("page")
    return {
        "file_name": doc.metadata.get("file_name", "unknown"),
        "page": page + 1 if isinstance(page, int) else None,
        "snippet": doc.page_content[:300],
    }
