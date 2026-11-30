"""Listing 5.1: Comparing splitters with summary statistics"""
import statistics

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

from rag.ingestion import load_documents

docs = load_documents("data")

splitters = {
    "character": CharacterTextSplitter(
        separator="\n\n", chunk_size=800, chunk_overlap=120),
    "recursive": RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120),
    "token": TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=200, chunk_overlap=30),
}

for name, splitter in splitters.items():
    chunks = splitter.split_documents(docs)
    sizes = [len(c.page_content) for c in chunks]
    print(f"{name:10s} n={len(chunks):4d} "
          f"mean={statistics.mean(sizes):6.0f} "
          f"min={min(sizes):5d} max={max(sizes):5d}")
