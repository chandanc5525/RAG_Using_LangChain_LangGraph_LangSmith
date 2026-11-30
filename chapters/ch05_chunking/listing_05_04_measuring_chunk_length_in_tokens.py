"""Listing 5.4: Measuring chunk length in tokens"""
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

token_splitter = (
    RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=220,
        chunk_overlap=40,
    )
)
token_chunks = token_splitter.split_documents(docs)
print(len(token_chunks), "chunks")
