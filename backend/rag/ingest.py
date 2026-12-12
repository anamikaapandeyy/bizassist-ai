"""
rag/ingest.py
Reads PDFs page by page, splits each page into overlapping word chunks
and stores them in ChromaDB with their source file and page number.
"""

import os
from pypdf import PdfReader

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP
from backend.rag.store import BUSINESS_COLLECTION, get_collection, session_collection_name


def extract_pages(path: str) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page that has text."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def chunk_words(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of `size` words, each overlapping the previous by `overlap` words."""
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size])
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def build_chunks(path: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Chunk a PDF page by page so every chunk keeps a single page number."""
    filename = os.path.basename(path)
    docs, metas, ids = [], [], []
    for page_no, text in extract_pages(path):
        for j, chunk in enumerate(chunk_words(text, size, overlap)):
            docs.append(chunk)
            metas.append({"source": filename, "page": page_no})
            ids.append(f"{filename}::p{page_no}::c{j}")
    return docs, metas, ids


def ingest_pdf(file_path: str, collection_name: str) -> int:
    """Index one PDF into a collection. Returns the number of chunks stored."""
    collection = get_collection(collection_name)
    docs, metas, ids = build_chunks(file_path)
    if not docs:
        raise ValueError("No text found in this PDF. It may be a scanned image.")

    # Re-uploading the same file replaces its old chunks instead of duplicating them
    filename = os.path.basename(file_path)
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(documents=docs, metadatas=metas, ids=ids)
    print(f"[ingest] {filename}: {len(docs)} chunks -> {collection_name}")
    return len(docs)


def ingest_upload(file_path: str, session_id: str) -> int:
    return ingest_pdf(file_path, session_collection_name(session_id))


def ingest_knowledge_base(folder: str) -> list[str]:
    """Index every PDF in the company knowledge-base folder."""
    if not os.path.isdir(folder):
        return []
    pdfs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".pdf"))
    for name in pdfs:
        try:
            ingest_pdf(os.path.join(folder, name), BUSINESS_COLLECTION)
        except ValueError as e:
            print(f"[ingest] skipped {name}: {e}")
    print(f"[ingest] knowledge base ready: {len(pdfs)} document(s)")
    return pdfs
