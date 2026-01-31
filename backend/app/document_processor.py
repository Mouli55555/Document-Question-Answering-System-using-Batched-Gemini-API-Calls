import os
from pathlib import Path
from PyPDF2 import PdfReader
import docx
from typing import List
from .storage import save_document_chunks
import math

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import json

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE_CHARS", 1200))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP_CHARS", 200))

# in-memory cache for search (simpler than adding DB)
INDEX = {}

def extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    texts = []
    for p in reader.pages:
        texts.append(p.extract_text() or "")
    return "\n".join(texts)

def extract_text_from_docx(path: Path) -> str:
    doc = docx.Document(str(path))
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(L, start + size)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == L:
            break
        start = max(0, end - overlap)
    return chunks

def process_document_file(document_id: str, filepath: str):
    p = Path(filepath)
    ext = p.suffix.lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(p)
    elif ext in (".docx",):
        text = extract_text_from_docx(p)
    else:
        text = extract_text_from_txt(p)
    chunks = chunk_text(text)
    save_document_chunks(document_id, chunks)
    # build index
    build_index_for_document(document_id, chunks)

def build_index_for_document(document_id: str, chunks: List[str]):
    if not chunks:
        INDEX[document_id] = {"vectorizer": None, "matrix": None, "chunks": []}
        return
    vectorizer = TfidfVectorizer(stop_words="english").fit(chunks)
    matrix = vectorizer.transform(chunks)
    INDEX[document_id] = {"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}
