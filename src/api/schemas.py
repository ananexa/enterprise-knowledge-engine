from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question or instruction.")
    session_id: Optional[str] = Field(
        default="default-session", description="Conversation or user session ID."
    )


class SourceCitation(BaseModel):
    source: str
    page: int
    rerank_score: float
    snippet: str


class QueryResponse(BaseModel):
    session_id: str
    query: str
    rewritten_query: str
    route: str
    answer: str
    eval_passed: bool
    retry_count: int
    total_latency_ms: float
    sources: List[SourceCitation]
    trace_logs: List[Dict[str, Any]]


class IngestResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int
    message: str