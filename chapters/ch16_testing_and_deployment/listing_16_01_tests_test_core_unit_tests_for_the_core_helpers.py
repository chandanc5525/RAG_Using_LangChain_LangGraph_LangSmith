"""Listing 16.1: `tests/test_core.py`: unit tests for the core helpers"""
"""Unit tests for small, pure helpers."""
from langchain_core.documents import Document

from app.core.chunking import split_documents
from app.core.context import build_context, label
from app.core.llm import ThinkFilter, strip_think


def test_strip_think():
    assert strip_think("<think>x</think>\n\nAnswer") == "Answer"


def test_think_filter_hides_reasoning():
    f = ThinkFilter()
    pieces = ["<thi", "nk>plan", "</think>", "\n\nHel", "lo"]
    out = "".join(f.feed(p) for p in pieces) + f.flush()
    assert out == "Hello"


def test_think_filter_passes_plain_text():
    f = ThinkFilter()
    out = "".join(f.feed(p) for p in ["Hi", " there"])
    assert out + f.flush() == "Hi there"


def test_chunks_have_ids_and_labels():
    doc = Document(page_content="word " * 400, metadata={
        "file_name": "a.pdf", "page": 0})
    chunks = split_documents([doc], 500, 50)
    assert len(chunks) > 1
    assert all(c.id for c in chunks)
    assert label(chunks[0]) == "a.pdf, p. 1"
    assert "[a.pdf, p. 1]" in build_context(chunks[:1])
