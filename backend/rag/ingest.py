"""
rag/ingest.py
Handles PDF ingestion into ChromaDB vector store.
Two collections:
  • "business_knowledge" — pre-loaded company docs from /docs
  • "session_<id>"       — per-user uploaded PDFs
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

# ── ChromaDB setup ───────────────────────────────────────────────────────────
CHROMA_DIR = "data/chroma_db"
os.makedirs(CHROMA_DIR, exist_ok=True)

client = chromadb.PersistentClient(path=CHROMA_DIR)

# Use sentence-transformers (free, runs locally — no API key needed for embeddings)
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

BUSINESS_COLLECTION = "business_knowledge"


def _get_or_create_collection(name: str):
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
        i += chunk_size - overlap
    return chunks


def _extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            texts.append(t)
    return "\n".join(texts)


def ingest_pdf(file_path: str, session_id: str = "default"):
    """Ingest a single PDF into the appropriate collection."""
    print(f"[INGEST] Starting: {file_path} → session={session_id}")

    collection_name = BUSINESS_COLLECTION if session_id == "business" else f"session_{session_id}"
    collection = _get_or_create_collection(collection_name)

    text = _extract_text_from_pdf(file_path)
    if not text.strip():
        print(f"[INGEST] Warning: no text extracted from {file_path}")
        return

    chunks = _chunk_text(text)
    filename = os.path.basename(file_path)

    # Remove old docs from same file to avoid duplicates on re-upload
    try:
        existing = collection.get(where={"source": filename})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    print(f"[INGEST] Done: {len(chunks)} chunks → '{collection_name}'")


def ingest_business_docs(docs_dir: str):
    """Ingest all PDFs in the /docs folder as business knowledge."""
    if not os.path.exists(docs_dir):
        return
    pdfs = [f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")]
    if not pdfs:
        print("[INGEST] No business documents found in /docs")
        return
    for pdf in pdfs:
        path = os.path.join(docs_dir, pdf)
        ingest_pdf(path, session_id="business")
    print(f"[INGEST] Business knowledge loaded: {len(pdfs)} document(s)")

