import os
import json
from typing import Dict, Any, List
from uuid import uuid4
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
DOCUMENTS_DIR = DATA_DIR / "documents"
SESSIONS_DIR = DATA_DIR / "sessions"

for d in [DATA_DIR, DOCUMENTS_DIR, SESSIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def new_document_record(filename: str, original_name: str) -> str:
    doc_id = uuid4().hex
    rec = {
        "document_id": doc_id,
        "filename": filename,
        "original_name": original_name,
        "status": "processing",
        "chunks": []
    }
    path = DOCUMENTS_DIR / f"{doc_id}.json"
    with open(path, "w") as f:
        json.dump(rec, f)
    return doc_id

def save_document_chunks(document_id: str, chunks: List[str]):
    path = DOCUMENTS_DIR / f"{document_id}.json"
    with open(path) as f:
        rec = json.load(f)
    rec["chunks"] = [{"chunk_id": i, "text": t} for i,t in enumerate(chunks)]
    rec["status"] = "completed"
    with open(path, "w") as f:
        json.dump(rec, f)

def get_document(document_id: str) -> Dict[str, Any]:
    path = DOCUMENTS_DIR / f"{document_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)

def list_chunks(document_id: str):
    doc = get_document(document_id)
    return doc.get("chunks", []) if doc else []

def new_session() -> str:
    sid = uuid4().hex
    rec = {"session_id": sid, "history": [] , "tokens_used": 0}
    with open(SESSIONS_DIR / f"{sid}.json", "w") as f:
        json.dump(rec, f)
    return sid

def append_session(session_id: str, role: str, content: str, meta: Dict = None):
    path = SESSIONS_DIR / f"{session_id}.json"
    with open(path) as f:
        rec = json.load(f)
    rec["history"].append({"role": role, "content": content, "meta": meta or {}})
    with open(path, "w") as f:
        json.dump(rec, f)

def get_session(session_id: str) -> Dict[str, Any]:
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)

def add_tokens(session_id: str, tokens: int):
    s = get_session(session_id)
    if s:
        s["tokens_used"] = s.get("tokens_used", 0) + tokens
        with open(SESSIONS_DIR / f"{session_id}.json", "w") as f:
            json.dump(s, f)
