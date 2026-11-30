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


@app.get("/health", response_model=HealthResponse)
def health(service: RAGService = Depends(get_service)):
    return service.health()


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(service: RAGService = Depends(get_service)):
    return [DocumentInfo(file_name=n, chunks=c)
            for n, c in service.list_documents().items()]


@app.post("/documents", response_model=DocumentInfo,
          status_code=201)
def upload_document(file: UploadFile,
                    service: RAGService = Depends(get_service)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, "Only PDF, TXT and MD files "
                                 "are supported.")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file exceeds 20 MB.")
    path = service.save_upload(name, data)
    chunks = service.ingest(path)
    if chunks == 0:
        service.delete_document(name)
        raise HTTPException(422, "No text could be extracted "
                                 "from this file.")
    return DocumentInfo(file_name=name, chunks=chunks)


@app.delete("/documents/{file_name}", status_code=204)
def delete_document(file_name: str,
                    service: RAGService = Depends(get_service)):
    if not service.delete_document(file_name):
        raise HTTPException(404, f"{file_name} is not indexed.")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest,
        service: RAGService = Depends(get_service)):
    history = [m.model_dump() for m in request.history]
    return service.ask(request.question, history)


@app.post("/ask/stream")
def ask_stream(request: AskRequest,
               service: RAGService = Depends(get_service)):
    history = [m.model_dump() for m in request.history]

    def events():
        for event in service.stream(request.question, history):
            yield json.dumps(event) + "\n"

    return StreamingResponse(events(),
                             media_type="application/x-ndjson")
