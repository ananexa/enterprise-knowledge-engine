from functools import lru_cache
from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.core.config import get_settings


@lru_cache()
def get_reranker_model() -> CrossEncoder:
    """Load and cache the Cross-Encoder reranking model."""
    settings = get_settings()
    return CrossEncoder(settings.reranker_model, device="cpu")


def rerank_documents(
    query: str,
    documents: List[Document],
    top_n: int = 3,
    score_threshold: float = -5.0,
) -> List[Document]:
    """Score and filter retrieved documents using a Cross-Encoder."""
    if not documents:
        return []

    reranker = get_reranker_model()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = []
    for doc, score in zip(documents, scores):
        if float(score) >= score_threshold:
            doc.metadata["rerank_score"] = round(float(score), 4)
            scored_docs.append((doc, float(score)))

    scored_docs.sort(key=lambda item: item[1], reverse=True)
    return [doc for doc, _ in scored_docs[:top_n]]
