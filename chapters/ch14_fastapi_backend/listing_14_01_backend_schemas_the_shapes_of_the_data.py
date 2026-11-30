"""Listing 14.1: `backend/schemas.py`: the shapes of the data"""
"""Request and response models for the API."""
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = []


class Source(BaseModel):
    file_name: str
    page: int | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class DocumentInfo(BaseModel):
    file_name: str
    chunks: int


class HealthResponse(BaseModel):
    status: str
    model: str
    llm_reachable: bool
    documents: int
