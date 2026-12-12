import os
import re
import threading

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import KNOWLEDGE_DIR, UPLOAD_DIR, FRONTEND_DIR, MAX_UPLOAD_MB
from backend.ai_service import answer_question, reset_memory, get_ai_status
from backend.rag.ingest import ingest_knowledge_base, ingest_upload
from backend import sessions

app = FastAPI(title="BizAssist API")

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,40}$")
kb_state = {"status": "indexing", "documents": []}


def _check_session(session_id: str) -> str:
    if not SESSION_RE.match(session_id or ""):
        raise HTTPException(status_code=400, detail="Invalid session id.")
    sessions.touch(session_id)
    return session_id


def _index_knowledge_base():
    try:
        kb_state["documents"] = ingest_knowledge_base(KNOWLEDGE_DIR)
        kb_state["status"] = "ready"
    except Exception as e:
        print(f"[startup] knowledge base indexing failed: {e}")
        kb_state["status"] = "error"


@app.on_event("startup")
def startup():
    sessions.clear_leftovers()
    sessions.start_cleanup()
    # Index company documents in the background so the server starts immediately
    threading.Thread(target=_index_knowledge_base, daemon=True).start()


# ── Frontend ────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ── Status ──────────────────────────────────────────────────────────────────
@app.get("/api/status")
def status():
    return {**get_ai_status(), "knowledge_base": kb_state["status"]}


# ── Chat ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    session_id: str
    use_uploaded: bool = True
    use_business_docs: bool = True


@app.post("/api/chat")
async def chat(req: ChatRequest):
    _check_session(req.session_id)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    if not (req.use_uploaded or req.use_business_docs):
        raise HTTPException(status_code=400, detail="Select at least one document source.")
    try:
        result = await run_in_threadpool(
            answer_question, question, req.session_id,
            req.use_business_docs, req.use_uploaded,
        )
    except Exception as e:
        print(f"[chat] error: {e}")
        raise HTTPException(status_code=502, detail="The AI service is unavailable right now. Please try again.")
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "standalone_question": result["standalone_question"],
    }


@app.post("/api/reset")
def reset(session_id: str = Form(...)):
    """New conversation: clear chat memory, keep this session's files."""
    reset_memory(_check_session(session_id))
    return {"ok": True}


@app.post("/api/end")
def end(session_id: str = Form(...)):
    """Called when the tab is refreshed or closed: delete the session's files."""
    if SESSION_RE.match(session_id or ""):
        sessions.end_session(session_id)
    return {"ok": True}


# ── Upload ──────────────────────────────────────────────────────────────────
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...), session_id: str = Form(...)):
    _check_session(session_id)
    name = os.path.basename(file.filename or "").replace(" ", "_")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")

    folder = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "wb") as f:
        f.write(data)

    # Indexed before responding, so the file is searchable as soon as the user sees "ready"
    try:
        chunks = await run_in_threadpool(ingest_upload, path, session_id)
    except ValueError as e:
        os.remove(path)
        raise HTTPException(status_code=400, detail=str(e))

    return {"filename": name, "chunks": chunks}


# ── Documents ───────────────────────────────────────────────────────────────
@app.get("/api/documents")
def list_documents(session_id: str):
    _check_session(session_id)
    folder = os.path.join(UPLOAD_DIR, session_id)
    uploaded = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    return {
        "business_docs": kb_state["documents"],
        "uploaded_docs": uploaded,
        "knowledge_base": kb_state["status"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)))