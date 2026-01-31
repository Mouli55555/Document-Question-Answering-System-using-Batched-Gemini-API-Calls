from typing import List, Tuple
import numpy as np
from .document_processor import INDEX
from .storage import get_document

def retrieve_relevant_chunks(document_ids, question, top_k=5):
    candidates = []

    for did in document_ids:
        idx = INDEX.get(did)
        if not idx or not idx.get("vectorizer"):
            continue

        v = idx["vectorizer"].transform([question])
        sims = (idx["matrix"] @ v.T).toarray().ravel()

        if sims.max() == 0:
            # 🔥 FALLBACK: take first chunks
            for i, text in enumerate(idx["chunks"][:top_k]):
                candidates.append((did, i, 0.0, text))
        else:
            top_indices = sims.argsort()[::-1][:top_k]
            for i in top_indices:
                candidates.append((did, i, float(sims[i]), idx["chunks"][i]))
        if not idx or not idx.get("chunks"):
            from .storage import get_document
            doc = get_document(did)
            if doc:
                for i, c in enumerate(doc["chunks"][:top_k]):
                    candidates.append((did, i, 0.0, c["text"]))
            continue


    return candidates

