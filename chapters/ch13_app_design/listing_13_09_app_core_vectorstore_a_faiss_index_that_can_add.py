"""Listing 13.9: `app/core/vectorstore.py`: a FAISS index that can add, replace and delete files"""
"""A persistent FAISS index that remembers which file
each chunk came from, so files can be replaced or removed."""
import json
from pathlib import Path

import faiss
from langchain_community.docstore.in_memory import (
    InMemoryDocstore,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class DocumentIndex:
    def __init__(self, embeddings: Embeddings, folder: Path):
        self.embeddings = embeddings
        self.folder = folder
        self.manifest_file = folder / "manifest.json"
        self.store = self._load_or_create()
        self.manifest: dict[str, list[str]] = (
            json.loads(self.manifest_file.read_text())
            if self.manifest_file.exists() else {})

    def _load_or_create(self) -> FAISS:
        if (self.folder / "index.faiss").exists():
            return FAISS.load_local(
                str(self.folder), self.embeddings,
                allow_dangerous_deserialization=True)
        dim = len(self.embeddings.embed_query("probe"))
        return FAISS(embedding_function=self.embeddings,
                     index=faiss.IndexFlatL2(dim),
                     docstore=InMemoryDocstore(),
                     index_to_docstore_id={})

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(self.folder))
        self.manifest_file.write_text(
            json.dumps(self.manifest, indent=2))

    def add(self, file_name: str,
            chunks: list[Document]) -> None:
        if file_name in self.manifest:
            self.delete(file_name, save=False)
        ids = [c.id for c in chunks]
        self.store.add_documents(chunks, ids=ids)
        self.manifest[file_name] = ids
        self.save()

    def delete(self, file_name: str, save: bool = True) -> bool:
        ids = self.manifest.pop(file_name, None)
        if not ids:
            return False
        self.store.delete(ids)
        if save:
            self.save()
        return True

    def files(self) -> dict[str, int]:
        return {name: len(ids)
                for name, ids in sorted(self.manifest.items())}

    def is_empty(self) -> bool:
        return self.store.index.ntotal == 0

    def search(self, query: str, k: int) -> list[Document]:
        if self.is_empty():
            return []
        k = min(k, self.store.index.ntotal)
        return self.store.similarity_search(query, k=k)
