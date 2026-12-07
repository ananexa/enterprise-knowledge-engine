import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from src.core.config import get_settings

Base = declarative_base()


class QueryTraceRecord(Base):
    """Database table storing execution telemetry and evaluation results."""

    __tablename__ = "query_traces"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    user_query = Column(Text, nullable=False)
    route_selected = Column(String(32), nullable=False)
    eval_passed = Column(Boolean, default=True)
    retry_count = Column(Integer, default=0)
    total_latency_ms = Column(Float, default=0.0)
    trace_details_json = Column(Text, default="[]")


def _get_session_factory():
    settings = get_settings()
    if settings.sqlite_db_url.startswith("sqlite:///"):
        db_file = settings.sqlite_db_url.replace("sqlite:///", "")
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(settings.sqlite_db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def save_query_trace(
    session_id: str,
    user_query: str,
    route_selected: str,
    eval_passed: bool,
    retry_count: int,
    total_latency_ms: float,
    trace_logs: List[Dict[str, Any]],
) -> None:
    """Persist a completed graph execution trace into SQLite."""
    SessionLocal = _get_session_factory()
    db = SessionLocal()
    try:
        record = QueryTraceRecord(
            session_id=session_id,
            user_query=user_query,
            route_selected=route_selected,
            eval_passed=eval_passed,
            retry_count=retry_count,
            total_latency_ms=round(total_latency_ms, 2),
            trace_details_json=json.dumps(trace_logs, ensure_ascii=False),
        )
        db.add(record)
        db.commit()
    finally:
        db.close()


def fetch_recent_traces(limit: int = 20) -> List[Dict[str, Any]]:
    """Retrieve recent execution traces for the observability dashboard."""
    SessionLocal = _get_session_factory()
    db = SessionLocal()
    try:
        rows = (
            db.query(QueryTraceRecord)
            .order_by(QueryTraceRecord.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": row.id,
                "session_id": row.session_id,
                "created_at": row.created_at.isoformat(),
                "user_query": row.user_query,
                "route_selected": row.route_selected,
                "eval_passed": row.eval_passed,
                "retry_count": row.retry_count,
                "total_latency_ms": row.total_latency_ms,
                "trace_details": json.loads(row.trace_details_json),
            }
            for row in rows
        ]
    finally:
        db.close()