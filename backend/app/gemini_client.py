import os
import requests
from typing import List

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_BATCH_LIMIT = int(os.environ.get("MAX_CHUNK_PROMPTS_PER_CALL", 6))


def _mock_gemini_answer(prompts: List[str], question: str):
    combined = " ".join(p[:300] for p in prompts)
    return {
        "answer": (
            f"Mock answer based on {len(prompts)} chunks.\n\n"
            f"Summary:\n{combined[:800]}..."
        ),
        "tokens_used": max(1, len(combined.split()))
    }


def query_gemini_batched(prompts: List[str], question: str):
    """
    Gemini call with safe fallback.
    """

    # ---------- MOCK MODE ----------
    if not GEMINI_API_KEY:
        return _mock_gemini_answer(prompts, question)

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-1.5-flash:generateContent"
        f"?key={GEMINI_API_KEY}"
    )

    headers = {"Content-Type": "application/json"}

    # Clean + reduce prompt size
    context = "\n\n".join(
        p.replace("[", "").replace("]", "")[:1200]
        for p in prompts
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "You are an AI assistant. Answer the question using ONLY the context below.\n\n"
                            f"Context:\n{context}\n\n"
                            f"Question:\n{question}"
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 512
        }
    }

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        r.raise_for_status()

        data = r.json()

        candidates = data.get("candidates", [])
        if not candidates:
            # Gemini responded but refused to generate
            return _mock_gemini_answer(prompts, question)

        content = candidates[0].get("content", {})
        parts = content.get("parts", [])

        if not parts or "text" not in parts[0]:
            return _mock_gemini_answer(prompts, question)

        answer = parts[0]["text"].strip()
        if not answer:
            return _mock_gemini_answer(prompts, question)

        return {
            "answer": answer,
            "tokens_used": len(answer.split())
        }

    except Exception as e:
        print("Gemini API error:", e)
        return _mock_gemini_answer(prompts, question)
