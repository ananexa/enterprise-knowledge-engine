# Enterprise Knowledge Intelligence Platform

An end-to-end Agentic Hybrid RAG & Observability Platform built with LangGraph, FastAPI, Qdrant, BM25, and Streamlit. Designed for high-precision enterprise document intelligence, dynamic query routing, self-corrective answer verification, and real-time execution telemetry.

---

## Key Architectural Highlights

* Multi-Stage Hybrid Retrieval: Combines dense semantic vector search (Qdrant + BAAI/bge-small-en-v1.5) with sparse keyword matching (BM25), fused and re-scored via a cross-encoder reranker (BAAI/bge-reranker-base).
* Agentic Workflow (LangGraph):
  * Query Analyzer & Router: Classifies intent and routes requests across hybrid_rag, web_search (DuckDuckGo), or calculator tools while rewriting ambiguous queries.
  * Self-Corrective Quality Evaluator: Audits generated responses against retrieved context to prevent hallucinations and triggers automatic query refinement loops when needed.
* Dual-LLM Inference Strategy (Groq): Uses openai/gpt-oss-20b for low-latency routing and quality evaluation, paired with openai/gpt-oss-120b for deep reasoning and grounded synthesis.
* Observability & Telemetry: Logs per-node latency, routing decisions, retry counts, and quality pass rates into a persistent SQLite store exposed via REST endpoints and a live Streamlit dashboard.

---
## 📸 Live Demo & Observability

### Enterprise Knowledge Assistant (Hybrid RAG + Citations)
![Enterprise Knowledge Assistant Demo](images/assistant-demo.png)

### System Telemetry & Quality Observability Dashboard
![Observability Dashboard Demo](images/observability-dashboard.png)
---
## Project Structure

`text
enterprise-knowledge-engine/
├── data/
│   ├── raw/                  # Source documents (PDF, TXT, MD)
│   └── processed/            # Qdrant vector store, BM25 index, SQLite telemetry DB
├── src/
│   ├── api/                  # FastAPI schemas, routes, and application entrypoint
│   ├── core/                 # Pydantic settings & LLM/Embedding factories
│   ├── graph/                # LangGraph state, nodes, edges, and workflow compiler
│   ├── ingestion/            # Document loaders, chunkers, and hybrid indexers
│   ├── observability/        # Structured logging and SQLite metrics persistence
│   ├── retrieval/            # Dense, sparse, hybrid fusion, and cross-encoder reranker
│   └── tools/                # Web search and safe mathematical evaluator tools
├── tests/                    # Automated API and workflow integration tests
├── ui/
│   └── app.py                # Streamlit interactive assistant & observability UI
├── .env.example              # Environment variable template
└── requirements.txt          # Project dependencies