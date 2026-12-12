"""
config.py
Paths and settings shared by the backend. Values can be overridden in .env.
"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KNOWLEDGE_DIR = os.path.join(BASE_DIR, os.getenv("KNOWLEDGE_DIR", "knowledge_base"))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# all-MiniLM-L6-v2 reads at most 256 word-pieces (roughly 190 words).
# Anything past that is cut off before embedding, so chunks are kept
# under that limit. See eval/README.md for the chunk-size comparison.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 180))   # words
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))
TOP_K = int(os.getenv("TOP_K", 5))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
BUSINESS_NAME = os.getenv("BUSINESS_NAME", "BizAssist")

MAX_UPLOAD_MB = 15
MEMORY_TURNS = 4   # previous question/answer pairs kept per session
SESSION_TTL_MINUTES = 60   # uploads of an inactive session are deleted after this

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)