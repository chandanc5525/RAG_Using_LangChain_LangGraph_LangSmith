"""Listing 4.2: Loading one text file and a whole folder"""
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
)

single = TextLoader("data/text_files/sample_text1.txt",
                    encoding="utf-8").load()
print(len(single), single[0].metadata)

folder = DirectoryLoader(
    "data/text_files",
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=False,
).load()

for d in folder:
    print(d.metadata["source"], len(d.page_content), "chars")
