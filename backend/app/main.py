import os
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pathlib import Path
from .storage import new_document_record, get_document, new_session, append_session, get_session, add_tokens
from .document_processor import process_document_file, build_index_for_document, INDEX
from .models import UploadResponse, DocumentStatus, ChunksResponse, AskRequest
from .gemini_client import query_gemini_batched
from .utils import retrieve_relevant_chunks
import shutil
import json
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io


app = FastAPI()
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    docs = []
    for p in Path("data/documents").glob("*.json"):
        docs.append(p.stem)
    return docs

@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    # Accept .pdf .txt .docx
    if not file.filename.lower().endswith((".pdf", ".txt", ".docx")):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    document_id = new_document_record(str(dest), file.filename)
    # call processing in background
    background_tasks.add_task(process_document_file, document_id, str(dest))
    return {"document_id": document_id, "status": "processing"}

@app.get("/documents/{document_id}/status")
def document_status(document_id: str):
    doc = get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    return {"document_id": document_id, "status": doc.get("status", "unknown"), "filename": doc.get("original_name")}

@app.get("/documents/{document_id}/chunks", response_model=ChunksResponse)
def document_chunks(document_id: str):
    doc = get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    return {"document_id": document_id, "chunks": doc.get("chunks", [])}

@app.post("/ask")
def ask(req: AskRequest):
    # 1. Ensure documents provided
    from .storage import DOCUMENTS_DIR

    doc_ids = req.document_ids or []

    if not doc_ids:
        # ALWAYS load from persisted storage directory
        doc_ids = [p.stem for p in DOCUMENTS_DIR.glob("*.json")]

    if not doc_ids:
        return JSONResponse({
            "answer": "No documents available. Please upload a document first.",
            "session_id": req.session_id or "",
            "source_chunks": [],
            "batch_size": 0,
            "tokens_used": 0
        })

    # 2. create session if none
    session_id = req.session_id or new_session()
    append_session(session_id, "user", req.question, {"document_ids": doc_ids})

    # 3. retrieve relevant chunks per document (top per doc)
    candidates = retrieve_relevant_chunks(doc_ids, req.question, top_k=5)
    
    if not candidates:
        answer = "No relevant chunks found for your question."
        append_session(session_id, "assistant", answer, {"source_chunks": []})
        return JSONResponse({"answer": answer, "session_id": session_id, "source_chunks": [], "batch_size": 0, "tokens_used": 0})

    # deduplicate and sort by score
    unique = []
    seen = set()
    for did, cid, score, text in candidates:
        key = f"{did}:{cid}"
        if key in seen:
            continue
        seen.add(key)
        unique.append((did, cid, score, text))

    # form prompt groups for batching
    max_per_call = int(os.environ.get("MAX_CHUNK_PROMPTS_PER_CALL", 6))
    prompts = []
    mapping = []
    for tup in unique:
        prompts.append(f"[{tup[0]}|chunk:{tup[1]}]\n{tup[3]}")
        mapping.append({"document_id": tup[0], "chunk_id": tup[1]})
    # if too many prompts, we pass as many as allowed (or implement multi-call aggregation)
    to_send = prompts[:max_per_call]
    mapping = mapping[:len(to_send)]
    # send to gemini (batched)
    gemini_res = query_gemini_batched(to_send, req.question)
    answer_text = gemini_res.get("answer", "")
    tokens = gemini_res.get("tokens_used", 0)
    # store assistant answer
    append_session(session_id, "assistant", answer_text, {"source_chunks": mapping})
    add_tokens(session_id, tokens)
    # response shape matches PDF: answer, session_id, source_chunks (doc/chunk pairs), batch_size
    resp = {
        "answer": answer_text,
        "session_id": session_id,
        "source_chunks": mapping,
        "batch_size": len(to_send),
        "tokens_used": tokens
    }
    return JSONResponse(resp)

@app.get("/session/{session_id}")
def get_session_endpoint(session_id: str):
    s = get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Not found")
    return s

@app.get("/session/{session_id}/export")
def export_session_pdf(session_id: str):
    s = get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Not found")
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    w, h = letter
    y = h - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, f"Session {session_id}")
    y -= 30
    c.setFont("Helvetica", 11)
    for item in s.get("history", []):
        text = f"{item['role'].upper()}: {item['content']}"
        # wrap text
        lines = []
        import textwrap
        lines = textwrap.wrap(text, width=95)
        for ln in lines:
            if y < 60:
                c.showPage()
                y = h - 50
            c.drawString(40, y, ln)
            y -= 14
        y -= 8
    c.save()
    buffer.seek(0)
    headers = {
        "Content-Disposition": f'attachment; filename="session_{session_id}.pdf"'
    }
    return StreamingResponse(buffer, media_type="application/pdf", headers=headers)
