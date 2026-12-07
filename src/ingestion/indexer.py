import pickle
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from src.core.config import get_settings
from src.core.llm_factory import get_embedding_model

COLLECTION_NAME = "enterprise_knowledge"


def get_qdrant_client() -> QdrantClient:
    """Initialize local persistent Qdrant client."""
    settings = get_settings()
    Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=settings.qdrant_path)


def build_hybrid_indices(chunks: List[Document]) -> int:
    """Index document chunks into both Qdrant (Dense) and BM25 (Sparse)."""
    if not chunks:
        return 0

    settings = get_settings()
    embeddings_model = get_embedding_model()
    texts = [chunk.page_content for chunk in chunks]

    # 1. Build Dense Vector Index in Qdrant
    vectors = embeddings_model.embed_documents(texts)
    vector_size = len(vectors[0])

    client = get_qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=idx,
            vector=vectors[idx],
            payload={
                "page_content": chunks[idx].page_content,
                "metadata": chunks[idx].metadata,
            },
        )
        for idx in range(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    client.close()

    # 2. Build Sparse BM25 Index and serialize to disk
    tokenized_corpus = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    bm25_path = Path(settings.bm25_index_path)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)

    return len(chunks)
