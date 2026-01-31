from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class UploadResponse(BaseModel):
    document_id: str
    status: str

class DocumentStatus(BaseModel):
    document_id: str
    status: str
    filename: str

class Chunk(BaseModel):
    chunk_id: int
    text: str

class ChunksResponse(BaseModel):
    document_id: str
    chunks: List[Chunk]

class AskRequest(BaseModel):
    session_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    question: str

class AskResponse(BaseModel):
    answer: str
    session_id: str
    source_chunks: List[Dict[str, Any]]
    batch_size: int
    tokens_used: int
