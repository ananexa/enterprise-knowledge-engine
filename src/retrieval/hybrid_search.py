import pickle
from pathlib import Path
from typing import Dict, List
from langchain_core.documents import Document
from src.core.config import get_settings
from src.core.llm_factory import get_embedding_model
from src.ingestion.indexer import COLLECTION_NAME, get_qdrant_client


def hybrid_retrieve(query: str, top_k: int = 8) -> List[Document]:
    """Perform Dense + BM25 search and merge results using RRF."""
    settings = get_settings()
    bm25_path = Path(settings.bm25_index_path)
    if not bm25_path.exists():
        return []

    # 1. Dense Search (Qdrant)
    embeddings_model = get_embedding_model()
    query_vector = embeddings_model.embed_query(query)

    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.close()
        return []

    dense_hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points
    client.close()

    dense_docs = [
        Document(
            page_content=hit.payload["page_content"],
            metadata=hit.payload["metadata"],
        )
        for hit in dense_hits
    ]

    # 2. Sparse Search (BM25)
    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)

    bm25 = bm25_data["bm25"]
    all_chunks: List[Document] = bm25_data["chunks"]
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    top_bm25_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]
    sparse_docs = [all_chunks[i] for i in top_bm25_indices if scores[i] > 0]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    k_constant = 60

    for rank, doc in enumerate(dense_docs):
        cid = doc.metadata.get("chunk_id", doc.page_content[:50])
        doc_map[cid] = doc
        rrf_scores[cid] = rrf_scores.get(
            cid, 0.0) + (1.0 / (k_constant + rank + 1))

    for rank, doc in enumerate(sparse_docs):
        cid = doc.metadata.get("chunk_id", doc.page_content[:50])
        doc_map[cid] = doc
        rrf_scores[cid] = rrf_scores.get(
            cid, 0.0) + (1.0 / (k_constant + rank + 1))

    sorted_cids = sorted(
        rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    return [doc_map[cid] for cid in sorted_cids[:top_k]]
