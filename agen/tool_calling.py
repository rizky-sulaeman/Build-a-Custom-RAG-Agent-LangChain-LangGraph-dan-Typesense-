
# Tool Calling — Real Typesense Retrieval
# Setiap tool memanggil TypesenseRetriever dengan collection & query_by yang sesuai.
# Hasil di-simplify via simplify_hits untuk format yang konsisten.

import json
from langchain.tools import tool
from retriever import TypesenseRetriever, simplify_hits
from typing import List, Dict, Any

"""
Tool retrieval menggunakan TypesenseRetriever (hybrid search) ke collection Typesense.
Masing-masing tool menarget collection yang berbeda:
- retrieve_faq → collection "faqs", search di field "prompt,completion"
- retrieve_doctor → collection "doctors", search di field "name,specialization_name,sub_specialization_name,hospital_names"
- retrieve_hospital → collection "hospitals", search di field "hospital,alias,city,address,province"

Setiap tool mengembalikan:
- List hits yang sudah di-simplify (content, details, scores)
- Mendukung adaptive retrieval: k kecil dulu, bisa diperbesar jika kurang

Format return: JSON string dari list of simplified hits.
"""

# ── Retriever instances (singleton per collection) ──────────────────

_faq_retriever = TypesenseRetriever(
    collection_name="faqs",
    query_by="prompt,completion",
    k=5,
)

_doctor_retriever = TypesenseRetriever(
    collection_name="doctors",
    query_by="name,specialization_name,sub_specialization_name,hospital_names",
    k=5,
)

_hospital_retriever = TypesenseRetriever(
    collection_name="hospitals",
    query_by="hospital,alias,city,address,province",
    k=5,
)


# ── Helper: evaluate retrieval quality ──────────────────────────────

def _compute_confidence(hits: List[Dict[str, Any]]) -> float:
    """Hitung confidence score dari simplified hits.
    
    Menggunakan kombinasi:
    1. Top-1 score (vector_distance terbaik, di-invert jadi similarity)
    2. Average score dari semua hits
    3. Ada tidaknya strong match (vector_distance < 0.3)
    
    Return: float 0.0 - 1.0
    """
    if not hits:
        return 0.0

    # Kumpulkan semua vector_distance yang ada
    distances = []
    for h in hits:
        vd = h.get("vector_distance")
        if vd is not None:
            distances.append(float(vd))

    if not distances:
        # Fallback: jika tidak ada vector_distance, cek text_match
        text_scores = [h.get("text_match_score", 0) for h in hits if h.get("text_match_score")]
        if text_scores:
            # Normalize text_match (biasanya sangat besar, normalize ke 0-1)
            max_possible = max(text_scores)
            return min(1.0, max_possible / 1e12) if max_possible > 0 else 0.0
        return 0.0

    # Convert vector_distance → similarity (lower distance = higher similarity)
    # Cosine distance range: 0 (identical) to 2 (opposite)
    similarities = [max(0.0, 1.0 - d) for d in distances]

    top1 = similarities[0]  # Best match
    avg = sum(similarities) / len(similarities)
    has_strong = any(d < 0.3 for d in distances)  # Strong match threshold

    # Weighted combination
    confidence = (top1 * 0.5) + (avg * 0.3) + (0.2 if has_strong else 0.0)
    return round(min(1.0, confidence), 4)


def _needs_more_results(hits: List[Dict[str, Any]], confidence: float) -> bool:
    """Tentukan apakah perlu retrieve lebih banyak hasil.
    
    Criteria:
    - Confidence terlalu rendah (< 0.4)
    - Tidak ada strong match di top-3
    - Kurang dari 3 hits
    """
    if len(hits) < 3:
        return True
    if confidence < 0.4:
        return True
    # Cek top-3 punya strong match
    top3_distances = []
    for h in hits[:3]:
        vd = h.get("vector_distance")
        if vd is not None:
            top3_distances.append(float(vd))
    if top3_distances and min(top3_distances) > 0.5:
        return True
    return False


# ── Retrieval Tools ─────────────────────────────────────────────────


@tool
def retrieve_faq(query: str) -> str:
    """Retrieve FAQ documents dari Typesense collection 'faqs'.
    Melakukan hybrid search (keyword + vector) dengan adaptive retrieval.
    Jika hasil awal kurang bagus, otomatis increase k untuk ambil lebih banyak.
    """
    # Step 1: Initial retrieval dengan k=5
    raw = _faq_retriever.search(query, mode="hybrid", k=5, alpha=0.5)
    hits = simplify_hits(raw)
    confidence = _compute_confidence(hits)

    # Step 2: Adaptive — jika kurang, increase k
    if _needs_more_results(hits, confidence):
        raw = _faq_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
        hits = simplify_hits(raw)
        confidence = _compute_confidence(hits)

    result = {
        "source": "FAQ Collection",
        "hits": hits,
        "confidence": confidence,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)


@tool
def retrieve_doctor(query: str) -> str:
    """Retrieve Doctor documents dari Typesense collection 'doctors'.
    Melakukan hybrid search (keyword + vector) dengan adaptive retrieval.
    Jika hasil awal kurang bagus, otomatis increase k untuk ambil lebih banyak.
    """
    # Step 1: Initial retrieval dengan k=5
    raw = _doctor_retriever.search(query, mode="hybrid", k=5, alpha=0.5)
    hits = simplify_hits(raw)
    confidence = _compute_confidence(hits)

    # Step 2: Adaptive — jika kurang, increase k
    if _needs_more_results(hits, confidence):
        raw = _doctor_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
        hits = simplify_hits(raw)
        confidence = _compute_confidence(hits)

    result = {
        "source": "Doctor Collection",
        "hits": hits,
        "confidence": confidence,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)


@tool
def retrieve_hospital(query: str) -> str:
    """Retrieve Hospital documents dari Typesense collection 'hospitals'.
    Melakukan hybrid search (keyword + vector) dengan adaptive retrieval.
    Jika hasil awal kurang bagus, otomatis increase k untuk ambil lebih banyak.
    """
    # Step 1: Initial retrieval dengan k=5
    raw = _hospital_retriever.search(query, mode="hybrid", k=5, alpha=0.5)
    hits = simplify_hits(raw)
    confidence = _compute_confidence(hits)

    # Step 2: Adaptive — jika kurang, increase k
    if _needs_more_results(hits, confidence):
        raw = _hospital_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
        hits = simplify_hits(raw)
        confidence = _compute_confidence(hits)

    result = {
        "source": "Hospital Collection",
        "hits": hits,
        "confidence": confidence,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)