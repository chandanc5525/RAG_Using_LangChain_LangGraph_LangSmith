"""Listing 14.2: `backend/main.py` (part 1): imports, application and service dependency"""
"""AskMyDocs REST API.
Run: uvicorn backend.main:app --reload"""
import json
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.core.loaders import SUPPORTED
from app.services.rag_service import RAGService
from backend.schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s %(name)s %(message)s")
MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="AskMyDocs API", version="1.0.0",
              description="Chat with your documents using a "
                          "local LLM served by Ollama.")


@lru_cache
def get_service() -> RAGService:
    """Create the service once; reuse it for every request."""
    return RAGService()
