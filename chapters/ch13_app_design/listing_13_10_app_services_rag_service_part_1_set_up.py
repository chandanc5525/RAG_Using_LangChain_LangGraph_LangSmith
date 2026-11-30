"""Listing 13.10: `app/services/rag_service.py` (part 1): set-up"""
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
