from functools import lru_cache
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from src.core.config import get_settings


@lru_cache()
def get_fast_llm() -> ChatGroq:
    """Fast, low-latency LLM for query routing and quality evaluation."""
    settings = get_settings()
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.fast_llm_model,
        temperature=0.0,
        max_tokens=1024,
    )


@lru_cache()
def get_reasoning_llm() -> ChatGroq:
    """High-capacity LLM for knowledge synthesis and final generation."""
    settings = get_settings()
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.reasoning_llm_model,
        temperature=0.2,
        max_tokens=2048,
    )


@lru_cache()
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Local dense embedding model for vector retrieval."""
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
