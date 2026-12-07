import time
from typing import Any, Dict, Literal, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from src.core.llm_factory import get_fast_llm, get_reasoning_llm
from src.graph.prompts import (
    EVALUATOR_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
)
from src.graph.state import AgentState
from src.observability.logger import get_logger
from src.retrieval.hybrid_search import hybrid_retrieve
from src.retrieval.reranker import rerank_documents
from src.tools.registry import execute_tool

logger = get_logger("graph.nodes")


class RouteDecision(BaseModel):
    route: Literal["hybrid_rag", "tool_execution", "direct_chat"] = Field(
        description="Selected execution path."
    )
    rewritten_query: str = Field(
        description="Optimized standalone query for retrieval or tools."
    )
    selected_tool: Optional[Literal["web_search", "calculator"]] = Field(
        default=None,
        description="Tool name if route is tool_execution, otherwise None.",
    )
    tool_input: Optional[str] = Field(
        default=None,
        description="Input string or math expression for the selected tool.",
    )


class QualityJudgment(BaseModel):
    passed: bool = Field(
        description="True if grounded and relevant; False otherwise."
    )
    feedback: str = Field(
        description="Brief explanation or guidance if passed is False."
    )


def _append_trace(
    state: AgentState, node_name: str, start_time: float, details: str
) -> list:
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logs = list(state.get("trace_logs", []))
    logs.append(
        {
            "node": node_name,
            "latency_ms": elapsed_ms,
            "details": details,
        }
    )
    return logs


def query_analyzer_node(state: AgentState) -> Dict[str, Any]:
    """Classify user intent, rewrite query, and select route/tool."""
    start = time.perf_counter()
    llm = get_fast_llm().with_structured_output(RouteDecision)

    query = state["user_query"]
    feedback = state.get("eval_feedback", "")
    prompt_text = f"User Query: {query}"
    if feedback:
        prompt_text += f"\nPrevious retrieval failed. Feedback: {feedback}"

    decision: RouteDecision = llm.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=prompt_text),
        ]
    )

    logger.info(
        f"Router='{decision.route}' | Query='{decision.rewritten_query}'"
    )
    logs = _append_trace(
        state,
        "query_analyzer",
        start,
        f"route={decision.route}, tool={decision.selected_tool}",
    )

    return {
        "route": decision.route,
        "rewritten_query": decision.rewritten_query,
        "selected_tool": decision.selected_tool,
        "tool_input": decision.tool_input or decision.rewritten_query,
        "trace_logs": logs,
    }


def hybrid_retriever_node(state: AgentState) -> Dict[str, Any]:
    """Retrieve candidate documents using Dense + BM25 hybrid search."""
    start = time.perf_counter()
    query = state.get("rewritten_query") or state["user_query"]
    docs = hybrid_retrieve(query=query, top_k=8)

    logger.info(f"Hybrid retriever fetched {len(docs)} candidate chunks.")
    logs = _append_trace(
        state, "hybrid_retriever", start, f"retrieved_count={len(docs)}"
    )
    return {"retrieved_docs": docs, "trace_logs": logs}


def rerank_and_context_node(state: AgentState) -> Dict[str, Any]:
    """Rerank candidate chunks and build formatted context with citations."""
    start = time.perf_counter()
    query = state.get("rewritten_query") or state["user_query"]
    docs = state.get("retrieved_docs", [])
    reranked = rerank_documents(query=query, documents=docs, top_n=3)
    context_blocks = []
    for doc in reranked:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 1)
        score = doc.metadata.get("rerank_score", 0.0)
        header = f"(Source: {src}, Page: {page}, Score: {score})"
        context_blocks.append(f"{header}\n{doc.page_content}")

    context_str = "\n\n---\n\n".join(context_blocks)
    logger.info(f"Reranker kept {len(reranked)} high-precision chunks.")
    logs = _append_trace(
        state, "rerank_context", start, f"reranked_count={len(reranked)}"
    )
    return {
        "reranked_docs": reranked,
        "context_str": context_str,
        "trace_logs": logs,
    }


def tool_router_node(state: AgentState) -> Dict[str, Any]:
    """Execute the selected external tool (web search or calculator)."""
    start = time.perf_counter()
    tool_name = state.get("selected_tool") or "web_search"
    tool_input = state.get("tool_input") or state["user_query"]
    output = execute_tool(tool_name, tool_input)

    logger.info(f"Executed tool '{tool_name}'.")
    logs = _append_trace(state, "tool_router", start, f"tool={tool_name}")
    return {
        "tool_output": output,
        "context_str": f"[Tool Output: {tool_name}]\n{output}",
        "trace_logs": logs,
    }


def generate_answer_node(state: AgentState) -> Dict[str, Any]:
    """Generate final grounded response using the reasoning LLM."""
    start = time.perf_counter()
    llm = get_reasoning_llm()

    query = state["user_query"]
    context = state.get("context_str", "")
    feedback = state.get("eval_feedback", "")

    user_prompt = f"Question: {query}\n\n"
    if context:
        user_prompt += f"Context:\n{context}\n\n"
    else:
        user_prompt += "Context: Direct conversational query.\n\n"

    if feedback:
        user_prompt += f"Evaluator Feedback to Address: {feedback}\n"

    response = llm.invoke(
        [
            SystemMessage(content=GENERATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    logs = _append_trace(state, "generate_answer", start, "answer_generated")
    return {"generation": response.content, "trace_logs": logs}


def quality_evaluator_node(state: AgentState) -> Dict[str, Any]:
    """Evaluate faithfulness and relevance; trigger retry if quality is low."""
    start = time.perf_counter()
    route = state.get("route", "direct_chat")
    current_retries = state.get("retry_count", 0)

    if route == "direct_chat":
        logs = _append_trace(
            state, "quality_evaluator", start, "skipped_direct_chat"
        )
        return {"eval_passed": True, "eval_feedback": "", "trace_logs": logs}

    llm = get_fast_llm().with_structured_output(QualityJudgment)
    eval_prompt = (
        f"User Query: {state['user_query']}\n\n"
        f"Provided Context:\n{state.get('context_str', 'None')}\n\n"
        f"Generated Answer:\n{state.get('generation', '')}"
    )

    judgment: QualityJudgment = llm.invoke(
        [
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=eval_prompt),
        ]
    )

    next_retry = current_retries if judgment.passed else current_retries + 1
    logger.info(f"Quality Eval Passed={judgment.passed} | Retry={next_retry}")
    logs = _append_trace(
        state,
        "quality_evaluator",
        start,
        f"passed={judgment.passed}, retry={next_retry}",
    )

    return {
        "eval_passed": judgment.passed,
        "eval_feedback": judgment.feedback,
        "retry_count": next_retry,
        "trace_logs": logs,
    }