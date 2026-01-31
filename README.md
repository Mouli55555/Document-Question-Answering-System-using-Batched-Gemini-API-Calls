# Document Q&A — FastAPI + Streamlit prototype

This project demonstrates a Document Question Answering system that:
- Accepts document uploads (.pdf, .docx, .txt).
- Extracts text, chunks it with overlap.
- Builds a TF-IDF index per document for retrieval.
- Issues *batched* prompts to an LLM provider (Gemini) or runs a mock if no API key is provided.
- Tracks tokens used per session and exports session history as PDF.

Reference task PDF: included by user. :contentReference[oaicite:1]{index=1}

## Quick start (Docker)
1. Copy `.env.example` to `.env` and fill `GEMINI_API_KEY` (optional). If you don't provide it the backend will use mock responses.
2. Run:
docker-compose up --build
3. UI: http://localhost:8501
API: http://localhost:8000
4. Endpoints to test:
- `GET /health`
- `POST /upload` (multipart/form-data file field named `file`)
- `GET /documents/{document_id}/status`
- `GET /documents/{document_id}/chunks`
- `POST /ask` JSON body: `{"question": "...", "session_id": null, "document_ids": ["..."]}`
- `GET /session/{session_id}`
- `GET /session/{session_id}/export` -> PDF

## Notes and configuration
- Change chunk and batching settings via `.env`:
- `CHUNK_SIZE_CHARS` (default 1200)
- `CHUNK_OVERLAP_CHARS` (default 200)
- `MAX_CHUNK_PROMPTS_PER_CALL` (default 6)
- Gemini integration: replace the placeholder endpoint in `backend/app/gemini_client.py` with the real endpoint and adjust the request/response parsing.
