"""Pydantic request and response schemas for the FastAPI backend."""

from typing import Any
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    topicId: str
    pages: int
    chunks: int


class ChatRequest(BaseModel):
    topicId: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=1, max_length=2000)


class SourceCitation(BaseModel):
    id: str
    pages: list[int]
    section: str
    score: float
    excerpt: str


class ImageResult(BaseModel):
    id: str
    filename: str
    title: str
    url: str
    score: float


class ChatDebug(BaseModel):
    top_score: float
    refused: bool = False
    model_mode: str = "ollama"


class ChatResponse(BaseModel):
    answer: str
    image: ImageResult | None = None
    sources: list[SourceCitation] = Field(default_factory=list)
    debug: ChatDebug


class HealthResponse(BaseModel):
    status: str
    ollama_reachable: bool
    llm_model: str
    embed_model: str
    llm_available: bool
    embed_available: bool
    fake_mode: bool
    details: dict[str, Any] = Field(default_factory=dict)
