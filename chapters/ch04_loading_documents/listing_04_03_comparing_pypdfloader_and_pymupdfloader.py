"""Listing 4.3: Comparing `PyPDFLoader` and `PyMuPDFLoader`"""
import time
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    PyPDFLoader,
)

PDF = ("data/pdf_files/Retrieval-Augmented Generation "
       "for Knowledge-Intensive NLP Tasks.pdf")

for name, cls in [("pypdf", PyPDFLoader),
                  ("pymupdf", PyMuPDFLoader)]:
    start = time.perf_counter()
    pages = cls(PDF).load()
    secs = time.perf_counter() - start
    chars = sum(len(p.page_content) for p in pages)
    print(f"{name:8s} pages={len(pages):3d} "
          f"chars={chars:7d} time={secs:.2f}s")

first = PyMuPDFLoader(PDF).load()[0]
print(sorted(first.metadata))
print(first.page_content[:300])
