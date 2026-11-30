"""Listing 5.2: Recursive splitting with start indices"""
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    add_start_index=True,
)
chunks = splitter.split_documents(docs)

c = chunks[5]
print(c.metadata["source"], c.metadata.get("page"),
      c.metadata["start_index"])
print(c.page_content[:200])
