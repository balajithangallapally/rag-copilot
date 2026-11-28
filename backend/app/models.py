from typing import Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single source citation linking an answer claim to a PDF page and quote."""

    citation_number: int = Field(..., ge=1)
    chunk_id: str
    file_name: str
    page_number: int = Field(..., ge=1)
    exact_quote: str


class ChatRequest(BaseModel):
    """Incoming user question with optional document filter."""

    query: str = Field(..., min_length=1)
    file_name: Optional[str] = None


class ChatResponse(BaseModel):
    """Structured, grounded RAG response with citations and follow-up suggestions."""

    answer: str
    confidence_score: int = Field(..., ge=0, le=100)
    is_grounded: bool
    citations: list[Citation] = Field(default_factory=list)
    suggested_followups: list[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """Metadata summary for an ingested PDF document."""

    file_name: str
    page_count: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)


class UploadResponse(BaseModel):
    """Response returned after ingesting a PDF document."""

    document: DocumentInfo
    message: str


class HealthResponse(BaseModel):
    """Health check response for keep-alive pings and provider diagnostics."""

    status: str
    providers: dict[str, bool]
