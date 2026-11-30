"""Listing 5.5: Splitting Markdown by headings, then by size"""
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

markdown = """# Installation
Install uv and create a virtual environment.
## Linux
Run the shell installer.
## Windows
Use the PowerShell installer.
# Usage
Run uv run main.py to start the assistant."""

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2")],
)
sections = header_splitter.split_text(markdown)
for s in sections:
    print(s.metadata, "->", s.page_content)

final = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50,
).split_documents(sections)
