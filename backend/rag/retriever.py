"""
rag/retriever.py
Finds the chunks most similar to a question, searching the company
knowledge base and/or the current user's own uploads (never other users').
"""

from backend.config import TOP_K
from backend.rag.store import BUSINESS_COLLECTION, get_collection, session_collection_name


def _search(collection_name: str, query: str, k: int) -> list[dict]:
    col = get_collection(collection_name)
    count = col.count()
    if count == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, count))
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page"),
            "score": round(1 - dist, 3),   # cosine similarity
        })
    return hits


def retrieve(
    query: str,
    session_id: str,
    use_business_docs: bool = True,
    use_uploaded: bool = True,
    k: int = TOP_K,
) -> list[dict]:
    """Return the top-k chunks across the selected sources, best match first."""
    hits = []
    if use_business_docs:
        hits += _search(BUSINESS_COLLECTION, query, k)
    if use_uploaded:
        hits += _search(session_collection_name(session_id), query, k)
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


def format_context(hits: list[dict]) -> str:
    """Number each chunk so the model can cite it as [1], [2], ..."""
    return "\n\n".join(
        f"[{i}] (from {h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, start=1)
    )
