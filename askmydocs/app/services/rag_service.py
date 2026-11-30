"""RAGService: the one class the API talks to."""
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings, settings as default_settings
from app.core.chunking import split_documents
from app.core.context import build_context, to_source
from app.core.embeddings import get_embeddings
from app.core.llm import ThinkFilter, get_llm, strip_think
from app.core.loaders import load_file
from app.core.prompts import (
    ABSTAIN, CONDENSE_PROMPT, RAG_PROMPT)
from app.core.vectorstore import DocumentIndex

logger = logging.getLogger(__name__)
NO_DOCUMENTS = ("No documents have been added yet. Upload a "
                "PDF, text or Markdown file first.")


class RAGService:
    def __init__(self, settings: Settings = default_settings):
        self.settings = settings
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index = DocumentIndex(get_embeddings(settings),
                                   settings.index_dir)
        llm = get_llm(settings)
        self.answer_chain = RAG_PROMPT | llm | StrOutputParser()
        self.condense_chain = (CONDENSE_PROMPT | llm
                               | StrOutputParser())
        self.lock = threading.Lock()

    def save_upload(self, file_name: str, data: bytes) -> Path:
        path = self.settings.upload_dir / file_name
        path.write_bytes(data)
        return path

    def ingest(self, path: Path) -> int:
        docs = load_file(path)
        chunks = split_documents(docs, self.settings.chunk_size,
                                 self.settings.chunk_overlap)
        if chunks:
            with self.lock:
                self.index.add(path.name, chunks)
        logger.info("Indexed %s: %d chunks", path.name,
                    len(chunks))
        return len(chunks)

    def list_documents(self) -> dict[str, int]:
        return self.index.files()

    def delete_document(self, file_name: str) -> bool:
        with self.lock:
            removed = self.index.delete(file_name)
        (self.settings.upload_dir / file_name).unlink(
            missing_ok=True)
        return removed

    def _standalone(self, question: str,
                    history: list[dict]) -> str:
        if not history:
            return question
        messages = [HumanMessage(m["content"])
                    if m["role"] == "user"
                    else AIMessage(m["content"])
                    for m in history[-6:]]
        rewritten = strip_think(self.condense_chain.invoke(
            {"history": messages, "question": question}))
        return rewritten or question

    def _prepare(self, question: str, history: list[dict]):
        standalone = self._standalone(question, history)
        docs = self.index.search(standalone,
                                 self.settings.top_k)
        inputs = {"context": build_context(docs),
                  "question": standalone}
        return docs, inputs

    def ask(self, question: str,
            history: list[dict] | None = None) -> dict:
        if self.index.is_empty():
            return {"answer": NO_DOCUMENTS, "sources": []}
        docs, inputs = self._prepare(question, history or [])
        answer = strip_think(self.answer_chain.invoke(inputs))
        return {"answer": answer or ABSTAIN,
                "sources": [to_source(d) for d in docs]}

    def stream(self, question: str,
               history: list[dict] | None = None
               ) -> Iterator[dict]:
        if self.index.is_empty():
            yield {"type": "token", "content": NO_DOCUMENTS}
            yield {"type": "done"}
            return
        docs, inputs = self._prepare(question, history or [])
        yield {"type": "sources",
               "sources": [to_source(d) for d in docs]}
        think = ThinkFilter()
        for piece in self.answer_chain.stream(inputs):
            text = think.feed(piece)
            if text:
                yield {"type": "token", "content": text}
        rest = think.flush()
        if rest:
            yield {"type": "token", "content": rest}
        yield {"type": "done"}

    def health(self) -> dict:
        try:
            r = httpx.get(f"{self.settings.base_url}/models",
                          timeout=3)
            reachable = r.status_code == 200
        except httpx.HTTPError:
            reachable = False
        return {"status": "ok" if reachable else "degraded",
                "model": self.settings.model,
                "llm_reachable": reachable,
                "documents": len(self.list_documents())}
