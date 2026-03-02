# Node 4: Aggregation (Merge & Weighted Fusion)
# ════════════════════════════════════════════════════════════════════
# Tugas:
#   1. Merge hasil dari semua agent yang dipanggil
#   2. Weighted Fusion scoring (semantic + keyword + collection weight)
#   3. Quality check: confidence threshold
#   4. Fallback jika semua agent gagal
#
# PENTING — AGAR TIDAK OVER-TRIGGER:
#   - Evaluasi berdasarkan: top-1 confidence, avg hybrid score, minimal 1 strong match
#   - TIDAK melakukan double ranking manual berbasis vector
#   - rerank_hybrid_matches=True sudah aktif di Typesense level
#
# RE-RANK SHORT (WEIGHTED FUSION):
#   Jika multi-agent merge:
#   final_score = (semantic_score * w1) + (keyword_score * w2) + (collection_weight * w3)

from langchain_core.messages import AIMessage
from agen.Schema import RAGState

"""
Node keempat: Aggregation.

Merge strategy:
- Single agent → langsung pakai results tanpa fusion
- Multi-agent → weighted fusion scoring + sort by final_score

Weighted Fusion Formula:
  final_score = (semantic_score * 0.45) + (keyword_score * 0.35) + (collection_weight * 0.20)

  Dimana:
  - semantic_score = 1 - vector_distance (0-1, higher = better)
  - keyword_score  = normalized text_match_score (0-1, higher = better)
  - collection_weight = bobot per collection:
      doctor: 0.9 (biasanya paling spesifik)
      hospital: 0.85
      faq: 0.8 (generalist)

Quality check:
  - top-1 confidence > CONFIDENCE_THRESHOLD → cukup
  - Avg confidence > CONFIDENCE_THRESHOLD * 0.7 → acceptable
  - Minimal 1 strong match (confidence > 0.6) → ada sinyal
  - Jika semua gagal → fallback message
"""

# ── Constants ───────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.45  # Batas minimum top-1 confidence

# Weights untuk fusion scoring
W_SEMANTIC = 0.45
W_KEYWORD = 0.35
W_COLLECTION = 0.20

# Collection weights (seberapa trusted collection ini)
COLLECTION_WEIGHTS = {
    "doctor": 0.90,
    "hospital": 0.85,
    "faq": 0.80,
}


def _compute_fusion_score(hit: dict, agent_name: str) -> float:
    """Hitung weighted fusion score untuk satu hit.

    Formula: (semantic * 0.45) + (keyword * 0.35) + (collection * 0.20)
    """
    # Semantic score: invert vector_distance
    vd = hit.get("vector_distance")
    semantic = max(0.0, 1.0 - float(vd)) if vd is not None else 0.0

    # Keyword score: normalize text_match_score
    tm = hit.get("text_match_score")
    try:
        tm_val = float(tm) if tm is not None else 0.0
    except (ValueError, TypeError):
        tm_val = 0.0
    if tm_val > 0:
        # text_match_score biasanya sangat besar (milyaran), normalize ke 0-1
        keyword = min(1.0, tm_val / 1e12)
    else:
        keyword = 0.0

    # Collection weight
    col_w = COLLECTION_WEIGHTS.get(agent_name, 0.8)

    return (semantic * W_SEMANTIC) + (keyword * W_KEYWORD) + (col_w * W_COLLECTION)


def _print_rerank_table(hits: list, agent_results: list, quality: dict):
    """Print tabel reranking ke console untuk debugging.

    Menampilkan:
    - Header dengan info agent dan quality
    - Tabel per-hit: rank, source, semantic, keyword, col_weight, fusion_score, content preview
    """
    print(f"\n{'─'*90}")
    print(f"  RERANKING DETAIL")
    print(f"{'─'*90}")

    # Info agents
    for ar in agent_results:
        print(f"  Agent: {ar['agent_name']:<10} | source: {ar.get('source', 'N/A'):<20} | confidence: {ar.get('confidence', 0):.4f}")
    print(f"  Quality: {quality['message']}")
    print()

    # Header tabel
    print(f"  {'Rank':<5} {'Agent':<10} {'Semantic':<10} {'Keyword':<10} {'ColW':<8} {'Fusion':<10} {'VecDist':<10} {'Content'}")
    print(f"  {'─'*5} {'─'*10} {'─'*10} {'─'*10} {'─'*8} {'─'*10} {'─'*10} {'─'*40}")

    for i, hit in enumerate(hits, 1):
        agent = hit.get("source_agent", "?")

        # Recompute components for display
        vd = hit.get("vector_distance")
        semantic = max(0.0, 1.0 - float(vd)) if vd is not None else 0.0

        tm = hit.get("text_match_score")
        try:
            tm_val = float(tm) if tm is not None else 0.0
        except (ValueError, TypeError):
            tm_val = 0.0
        keyword = min(1.0, tm_val / 1e12) if tm_val > 0 else 0.0

        col_w = COLLECTION_WEIGHTS.get(agent, 0.8)
        fusion = hit.get("fusion_score", 0.0)
        vd_str = f"{float(vd):.4f}" if vd is not None else "N/A"

        # Content preview (first 45 chars)
        content = hit.get("content", "") or ""
        details = hit.get("details", {}) or {}
        if content:
            preview = content[:45].replace("\n", " ")
        elif details:
            # Untuk doctor/hospital yang tidak punya content field
            preview = ", ".join(f"{k}={v}" for k, v in list(details.items())[:3])[:45]
        else:
            preview = "(empty)"

        print(f"  {i:<5} {agent:<10} {semantic:<10.4f} {keyword:<10.6f} {col_w:<8.2f} {fusion:<10.4f} {vd_str:<10} {preview}")

    print(f"{'─'*90}\n")


def _evaluate_quality(agent_results: list) -> dict:
    """Evaluasi kualitas keseluruhan dari semua agent results.

    Return dict:
      - is_sufficient: bool (apakah hasil cukup baik)
      - top1_confidence: float
      - avg_confidence: float
      - has_strong_match: bool
      - message: str (penjelasan)
    """
    if not agent_results:
        return {
            "is_sufficient": False,
            "top1_confidence": 0.0,
            "avg_confidence": 0.0,
            "has_strong_match": False,
            "message": "Tidak ada hasil dari agent manapun.",
        }

    confidences = [ar.get("confidence", 0.0) for ar in agent_results]
    top1 = max(confidences)
    avg = sum(confidences) / len(confidences)
    has_strong = any(c > 0.6 for c in confidences)

    is_sufficient = (
        top1 >= CONFIDENCE_THRESHOLD
        or (avg >= CONFIDENCE_THRESHOLD * 0.7 and has_strong)
    )

    return {
        "is_sufficient": is_sufficient,
        "top1_confidence": round(top1, 4),
        "avg_confidence": round(avg, 4),
        "has_strong_match": has_strong,
        "message": (
            f"top1={top1:.4f}, avg={avg:.4f}, strong_match={has_strong}, "
            f"threshold={CONFIDENCE_THRESHOLD}"
        ),
    }


def aggregation_node(state: RAGState) -> dict:
    """Node 4: Aggregation — merge & weighted fusion dari semua agent results.

    Logic:
    1. Single agent → langsung pakai context tanpa fusion
    2. Multi-agent → weighted fusion scoring + sort
    3. Quality check → fallback jika semua gagal
    """
    agent_results = state.get("agent_results", [])

    if not agent_results:
        return {
            "aggregated_results": [],
            "messages": [AIMessage(content="[Aggregation] No agent results to aggregate.")],
        }

    # ── Quality evaluation ──────────────────────────────────────────
    quality = _evaluate_quality(agent_results)

    # ── Single agent → langsung pakai ──────────────────────────────
    if len(agent_results) == 1:
        ar = agent_results[0]
        enriched_hits = []
        for hit in ar.get("results", []):
            enriched = dict(hit)
            enriched["fusion_score"] = _compute_fusion_score(hit, ar["agent_name"])
            enriched["source_agent"] = ar["agent_name"]
            enriched["source_collection"] = ar.get("source", "")
            enriched_hits.append(enriched)

        # Sort by fusion_score descending
        enriched_hits.sort(key=lambda x: x.get("fusion_score", 0), reverse=True)

        # ── Print reranking detail ──────────────────────────────────
        _print_rerank_table(enriched_hits, agent_results, quality)

        return {
            "aggregated_results": enriched_hits,
            "messages": [AIMessage(content=(
                f"[Aggregation] SINGLE agent='{ar['agent_name']}' | "
                f"hits={len(enriched_hits)} | "
                f"confidence={ar.get('confidence', 0):.4f} | "
                f"quality={quality['message']}"
            ))],
        }

    # ── Multi-agent → weighted fusion merge ────────────────────────
    all_hits = []
    for ar in agent_results:
        agent_name = ar.get("agent_name", "unknown")
        for hit in ar.get("results", []):
            enriched = dict(hit)
            enriched["fusion_score"] = _compute_fusion_score(hit, agent_name)
            enriched["source_agent"] = agent_name
            enriched["source_collection"] = ar.get("source", "")
            all_hits.append(enriched)

    # Sort by fusion_score descending
    all_hits.sort(key=lambda x: x.get("fusion_score", 0), reverse=True)

    # Deduplicate: jika ada duplicate content dari agent berbeda, ambil yang score tertinggi
    seen_ids = set()
    deduped = []
    for hit in all_hits:
        hit_id = hit.get("id", "")
        # Jika ID kosong, gunakan content hash sebagai key
        content_key = hit_id or hash(hit.get("content", "")[:100])
        if content_key not in seen_ids:
            seen_ids.add(content_key)
            deduped.append(hit)

    # ── Print reranking detail ──────────────────────────────────
    _print_rerank_table(deduped, agent_results, quality)

    agents_info = ", ".join(
        f"{ar['agent_name']}({ar.get('confidence', 0):.4f})"
        for ar in agent_results
    )

    return {
        "aggregated_results": deduped,
        "messages": [AIMessage(content=(
            f"[Aggregation] MULTI-AGENT merge | agents=[{agents_info}] | "
            f"total_hits={len(deduped)} (from {len(all_hits)}) | "
            f"quality={quality['message']}"
        ))],
    }
