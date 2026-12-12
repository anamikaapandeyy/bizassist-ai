"""
rag/store.py
One shared ChromaDB client and embedding function for ingest and retrieval.

Collections:
  - "business_knowledge"  : company documents from knowledge_base/
  - "user_<session_id>"   : PDFs uploaded by one user session only
"""

import chromadb
from chromadb.utils import embedding_functions

from backend.config import CHROMA_DIR, EMBEDDING_MODEL

BUSINESS_COLLECTION = "business_knowledge"

client = chromadb.PersistentClient(path=CHROMA_DIR)

# Runs locally, no API key needed for embeddings
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)


def session_collection_name(session_id: str) -> str:
    return f"user_{session_id}"


def get_collection(name: str):
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
