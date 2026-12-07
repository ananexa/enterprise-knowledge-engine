from functools import lru_cache
from langgraph.graph import END, StateGraph
from src.graph.nodes import (
    generate_answer_node,
    hybrid_retriever_node,
    quality_evaluator_node,
    query_analyzer_node,
    rerank_and_context_node,
    tool_router_node,
)
from src.graph.state import AgentState


def route_after_analysis(state: AgentState) -> str:
    """Route execution based on Query Analyzer decision."""
    route = state.get("route")
    if route == "hybrid_rag":
        return "hybrid_retriever"
    if route == "tool_execution":
        return "tool_router"
    return "generate_answer"


def route_after_evaluation(state: AgentState) -> str:
    """Decide whether to finish or self-correct based on quality evaluation."""
    if state.get("eval_passed", True):
        return END

    if state.get("retry_count", 0) >= 2:
        return END

    if state.get("route") == "hybrid_rag" and not state.get("reranked_docs"):
        return "query_analyzer"

    return "generate_answer"


@lru_cache()
def get_compiled_graph():
    """Build and compile the stateful Enterprise Knowledge Engine graph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("hybrid_retriever", hybrid_retriever_node)
    workflow.add_node("rerank_context", rerank_and_context_node)
    workflow.add_node("tool_router", tool_router_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("quality_evaluator", quality_evaluator_node)

    workflow.set_entry_point("query_analyzer")

    workflow.add_conditional_edges(
        "query_analyzer",
        route_after_analysis,
        {
            "hybrid_retriever": "hybrid_retriever",
            "tool_router": "tool_router",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_edge("hybrid_retriever", "rerank_context")
    workflow.add_edge("rerank_context", "generate_answer")
    workflow.add_edge("tool_router", "generate_answer")
    workflow.add_edge("generate_answer", "quality_evaluator")

    workflow.add_conditional_edges(
        "quality_evaluator",
        route_after_evaluation,
        {
            "query_analyzer": "query_analyzer",
            "generate_answer": "generate_answer",
            END: END,
        },
    )

    return workflow.compile()