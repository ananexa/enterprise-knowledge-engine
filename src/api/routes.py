import shutil
import time
from pathlib import Path
from typing import Any, Dict, List
from fastapi import APIRouter, File, HTTPException, UploadFile
from src.api.schemas import (
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
)
from src.graph.workflow import get_compiled_graph
from src.ingestion.chunker import split_documents
from src.ingestion.indexer import build_hybrid_indices
from src.ingestion.loader import load_documents_from_directory
from src.observability.logger import get_logger
from src.observability.metrics_store import (
    fetch_recent_traces,
    save_query_trace,
)

logger = get_logger("api.routes")
router = APIRouter(prefix="/api/v1", tags=["Enterprise Knowledge Engine"])

RAW_DATA_DIR = Path("data/raw")
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


@router.post("/query", response_model=QueryResponse)
def run_agent_query(payload: QueryRequest) -> QueryResponse:
    """Execute the LangGraph reasoning pipeline and persist telemetry."""
    start_time = time.perf_counter()
    graph = get_compiled_graph()

    initial_state: Dict[str, Any] = {
        "session_id": payload.session_id or "default-session",
        "user_query": payload.query,
        "retry_count": 0,
        "trace_logs": [],
    }

    try:
        result = graph.invoke(initial_state)
    except Exception as exc:
        logger.error(f"Graph execution error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    route_selected = result.get("route", "unknown")
    eval_passed = bool(result.get("eval_passed", True))
    retry_count = int(result.get("retry_count", 0))
    trace_logs = result.get("trace_logs", [])

    sources: List[SourceCitation] = []
    for doc in result.get("reranked_docs", []):
        sources.append(
            SourceCitation(
                source=str(doc.metadata.get("source", "unknown")),
                page=int(doc.metadata.get("page", 1)),
                rerank_score=float(doc.metadata.get("rerank_score", 0.0)),
                snippet=doc.page_content[:220] + "...",
            )
        )

    save_query_trace(
     initial_state["session_id"],
     payload.query,
     route_selected,
     eval_passed,
     retry_count,
     total_latency_ms,
     trace_logs,
     )

    return QueryResponse(
        session_id=initial_state["session_id"],
        query=payload.query,
        rewritten_query=result.get("rewritten_query", payload.query),
        route=route_selected,
        answer=result.get("generation", ""),
        eval_passed=eval_passed,
        retry_count=retry_count,
        total_latency_ms=total_latency_ms,
        sources=sources,
        trace_logs=trace_logs,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """Upload a new document and rebuild hybrid search indices."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: PDF, TXT, MD.",
        )

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = RAW_DATA_DIR / file.filename

    try:
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        docs = load_documents_from_directory(str(RAW_DATA_DIR))
        chunks = split_documents(docs)
        indexed_count = build_hybrid_indices(chunks)
    except Exception as exc:
        logger.error(f"Ingestion failed for {file.filename}: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    return IngestResponse(
        status="success",
        filename=file.filename,
        chunks_indexed=indexed_count,
        message=f"Successfully indexed '{file.filename}' into hybrid store.",
    )


@router.get("/traces")
def get_observability_traces(limit: int = 25) -> List[Dict[str, Any]]:
    """Fetch recent query execution traces from SQLite."""
    return fetch_recent_traces(limit=limit)