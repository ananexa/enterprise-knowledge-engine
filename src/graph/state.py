from typing import Any, Dict, List, Literal, Optional, TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict):
    """Shared state passed across all nodes in the LangGraph workflow."""

    session_id: str
    user_query: str
    rewritten_query: str

    # Routing decisions
    route: Literal["hybrid_rag", "tool_execution", "direct_chat"]
    selected_tool: Optional[str]
    tool_input: Optional[str]

    # Retrieval & tool outputs
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    tool_output: Optional[str]
    context_str: str

    # Generation & self-correction loop
    generation: str
    eval_passed: bool
    eval_feedback: str
    retry_count: int

    # Observability telemetry
    trace_logs: List[Dict[str, Any]]