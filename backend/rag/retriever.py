"""
rag/retriever.py
Retrieves relevant document chunks from ChromaDB for a given query.
"""

import os
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "data/chroma_db"
os.makedirs(CHROMA_DIR, exist_ok=True)

client = chromadb.PersistentClient(path=CHROMA_DIR)

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

BUSINESS_COLLECTION = "business_knowledge"


def _collection_exists(name: str) -> bool:
    try:
        client.get_collection(name=name, embedding_function=embedding_fn)
        return True
    except Exception:
        return False


def retrieve_context(
    query: str,
    session_id: str = "default",
    use_uploaded: bool = True,
    use_business_docs: bool = True,
    n_results: int = 5,
) -> str:
    """
    Fetch the most relevant chunks for `query` from:
      - business_knowledge collection  (if use_business_docs)
      - session_<id> collection         (if use_uploaded)
    Returns a concatenated context string.
    """
    chunks = []

    def _query_collection(name: str):
        if not _collection_exists(name):
            return
        col = client.get_collection(name=name, embedding_function=embedding_fn)
        if col.count() == 0:
            return
        results = col.query(query_texts=[query], n_results=min(n_results, col.count()))
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for doc, meta in zip(docs, metas):
            source = meta.get("source", "unknown")
            chunks.append(f"[Source: {source}]\n{doc}")

    if use_business_docs:
        _query_collection(BUSINESS_COLLECTION)

    if use_uploaded:
        all_collections = [c.name for c in client.list_collections()]
    for col_name in all_collections:
        if col_name.startswith("session_"):
            _query_collection(col_name)

    if not chunks:
        return ""

    return "\n\n---\n\n".join(chunks)
