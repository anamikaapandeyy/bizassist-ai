import webbrowser
import threading
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import shutil, os, threading

from backend.ai_service import ask_ai, get_ai_status
from backend.rag.ingest import ingest_pdf, ingest_business_docs

app = FastAPI(title="AI Business Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "data/uploads"
BUSINESS_DOCS_DIR = "docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(BUSINESS_DOCS_DIR, exist_ok=True)

# Pre-load business docs on startup
@app.on_event("startup")
async def startup_event():
    threading.Thread(target=ingest_business_docs, args=(BUSINESS_DOCS_DIR,), daemon=True).start()
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    """Ingest all PDFs in /docs folder as business knowledge on startup"""
    threading.Thread(target=ingest_business_docs, args=(BUSINESS_DOCS_DIR,), daemon=True).start()

# ── Serve frontend ──────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "index.html"))

# ── Health ──────────────────────────────────────────────────────────────────
@app.get("/api/status")
def status():
    return get_ai_status()

# ── Chat ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    use_uploaded: bool = True
    use_business_docs: bool = True

@app.post("/api/chat")
async def chat(req: ChatRequest):
    try:
        answer = ask_ai(
            question=req.question,
            session_id=req.session_id,
            use_uploaded=req.use_uploaded,
            use_business_docs=req.use_business_docs,
        )
        return {"answer": answer, "session_id": req.session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Upload PDF ───────────────────────────────────────────────────────────────
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...), session_id: str = "default"):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = file.filename.replace(" ", "_")
    file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest asynchronously so response is immediate
    threading.Thread(target=ingest_pdf, args=(file_path, session_id), daemon=True).start()

    return {
        "message": f"'{file.filename}' uploaded successfully. Processing…",
        "filename": file.filename,
        "session_id": session_id,
    }

# ── List documents ───────────────────────────────────────────────────────────
@app.get("/api/documents")
def list_documents():
    business = []
    if os.path.exists(BUSINESS_DOCS_DIR):
        business = [f for f in os.listdir(BUSINESS_DOCS_DIR) if f.lower().endswith(".pdf")]

    uploaded = []
    if os.path.exists(UPLOAD_DIR):
        uploaded = list({
            f.split("_", 1)[1] for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")
        })

    return {"business_docs": business, "uploaded_docs": uploaded}

# ── Admin: add business doc ──────────────────────────────────────────────────
@app.post("/api/admin/upload-business-doc")
async def upload_business_doc(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join(BUSINESS_DOCS_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    threading.Thread(target=ingest_pdf, args=(file_path, "business"), daemon=True).start()
    return {"message": f"Business document '{file.filename}' added and being indexed."}
