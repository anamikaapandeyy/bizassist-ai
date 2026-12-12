"""
sessions.py
Uploaded files are private to one browser session and temporary.

  - Each page load in the browser creates a new session id.
  - When the tab is refreshed or closed, the browser asks the server to end
    the session, and its files, index and chat memory are deleted.
  - As a backup, any session inactive for SESSION_TTL_MINUTES is deleted
    by a background clean-up loop.
  - On startup, leftovers from a previous run are removed.
"""

import os
import shutil
import threading
import time

from backend.config import UPLOAD_DIR, SESSION_TTL_MINUTES
from backend.rag.store import client, session_collection_name

_last_seen: dict[str, float] = {}
_lock = threading.Lock()


def touch(session_id: str):
    with _lock:
        _last_seen[session_id] = time.time()


def end_session(session_id: str):
    """Delete a session's uploaded files, vector collection and chat memory."""
    from backend.ai_service import reset_memory

    with _lock:
        _last_seen.pop(session_id, None)
    shutil.rmtree(os.path.join(UPLOAD_DIR, session_id), ignore_errors=True)
    try:
        client.delete_collection(session_collection_name(session_id))
    except Exception:
        pass   # the session never uploaded anything
    reset_memory(session_id)


def _collection_names() -> list[str]:
    # Depending on the ChromaDB version, list_collections returns names or objects
    return [c if isinstance(c, str) else c.name for c in client.list_collections()]


def clear_leftovers():
    """Remove uploads and user collections left over from a previous server run."""
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    for name in _collection_names():
        if name.startswith("user_"):
            client.delete_collection(name)


def _cleanup_loop():
    while True:
        time.sleep(300)
        cutoff = time.time() - SESSION_TTL_MINUTES * 60
        with _lock:
            expired = [s for s, t in _last_seen.items() if t < cutoff]
        for session_id in expired:
            end_session(session_id)
            print(f"[sessions] removed inactive session {session_id}")


def start_cleanup():
    threading.Thread(target=_cleanup_loop, daemon=True).start()