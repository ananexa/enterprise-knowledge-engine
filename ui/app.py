import uuid
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise Knowledge Engine",
    page_icon="🧠",
    layout="wide",
)

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []


def check_api_health() -> dict:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass
    return {}


def render_response_metadata(meta: dict) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Route", meta.get("route", "N/A"))
    col2.metric("Latency", f"{meta.get('total_latency_ms', 0)} ms")
    col3.metric(
        "Quality Check",
        "Passed" if meta.get("eval_passed") else "Flagged",
    )
    col4.metric("Self-Corrections", meta.get("retry_count", 0))

    if meta.get("sources"):
        with st.expander("Retrieved & Reranked Citations"):
            for idx, src in enumerate(meta["sources"], start=1):
                st.markdown(
                    f"{idx}. {src['source']} (Page {src['page']}) — "
                    f"Rerank Score: {src['rerank_score']:.4f}"
                )
                st.caption(src["snippet"])

    if meta.get("trace_logs"):
        with st.expander("LangGraph Node Execution Trace"):
            st.dataframe(
                pd.DataFrame(meta["trace_logs"]),
                use_container_width=True,
                hide_index=True,
            )


with st.sidebar:
    st.title("Enterprise Knowledge")
    st.caption("Agentic Hybrid RAG & Observability")

    health = check_api_health()
    if health:
        st.success("API Server: Online")
        st.markdown(f"Fast Model: {health.get('fast_model', 'N/A')}")
        st.markdown(
            f"Reasoning Model: {health.get('reasoning_model', 'N/A')}"
        )
    else:
        st.error("API Server: Offline (Start FastAPI first)")

    st.divider()
    st.subheader("Knowledge Base Ingestion")
    uploaded_file = st.file_uploader(
        "Upload policy or technical document",
        type=["pdf", "txt", "md"],
    )

    if uploaded_file is not None and st.button(
        "Index Document", use_container_width=True
    ):
        with st.spinner("Chunking and building hybrid indices..."):
            try:
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                }
                res = requests.post(
                    f"{API_BASE_URL}/api/v1/ingest", files=files, timeout=60
                )
                if res.status_code == 200:
                    data = res.json()
                    st.success(
                        f"Indexed {data['chunks_indexed']} chunks "
                        f"from {data['filename']}"
                    )
                else:
                    st.error(f"Error: {res.text}")
            except requests.RequestException as exc:
                st.error(f"Connection failed: {exc}")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
        st.rerun()


tab_chat, tab_obs = st.tabs(
    ["Enterprise Assistant", "Observability Dashboard"]
)

with tab_chat:
    st.header("Enterprise Knowledge Assistant")
    st.caption(f"Active Session ID: {st.session_state.session_id}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                render_response_metadata(msg["meta"])
    user_prompt = st.chat_input(
        "Ask about policies, calculations, or web search..."
    )

    if user_prompt:
        st.session_state.messages.append(
            {"role": "user", "content": user_prompt}
        )
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking and executing LangGraph workflow..."):
                try:
                    payload = {
                        "query": user_prompt,
                        "session_id": st.session_state.session_id,
                    }
                    response = requests.post(
                        f"{API_BASE_URL}/api/v1/query",
                        json=payload,
                        timeout=90,
                    )
                    if response.status_code == 200:
                        result = response.json()
                        answer_text = result["answer"]
                        st.markdown(answer_text)

                        meta_info = {
                            "route": result["route"],
                            "total_latency_ms": result["total_latency_ms"],
                            "eval_passed": result["eval_passed"],
                            "retry_count": result["retry_count"],
                            "sources": result["sources"],
                            "trace_logs": result["trace_logs"],
                        }
                        render_response_metadata(meta_info)

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "meta": meta_info,
                            }
                        )
                    else:
                        st.error(
                            f"API Error ({response.status_code}): "
                            f"{response.text}"
                        )
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI server: {exc}")


with tab_obs:
    st.header("System Telemetry & Quality Observability")
    if st.button("Refresh Metrics"):
        st.rerun()

    try:
        traces_resp = requests.get(
            f"{API_BASE_URL}/api/v1/traces?limit=50", timeout=10
        )
        if traces_resp.status_code == 200:
            traces_data = traces_resp.json()
            if traces_data:
                df = pd.DataFrame(traces_data)
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Logged Queries", len(df))
                m2.metric(
                    "Average Latency",
                    f"{round(df['total_latency_ms'].mean(), 1)} ms",
                )
                pass_rate = round((df["eval_passed"].mean()) * 100, 1)
                m3.metric("Quality Pass Rate", f"{pass_rate}%")

                st.subheader("Recent Execution Traces")
                display_cols = [
                    "created_at",
                    "session_id",
                    "user_query",
                    "route_selected",
                    "eval_passed",
                    "retry_count",
                    "total_latency_ms",
                ]
                available_cols = [c for c in display_cols if c in df.columns]
                st.dataframe(
                    df[available_cols],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(
                    "No traces logged yet."
                    "Ask a question in the Assistant tab!"
                )
        else:
            st.error("Failed to fetch traces from API.")
    except requests.RequestException as exc:
        st.warning(f"API server is not reachable: {exc}")
