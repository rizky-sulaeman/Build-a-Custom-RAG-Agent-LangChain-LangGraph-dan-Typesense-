# Node 3: Specialized Agent Nodes (FAQ / Doctor / Hospital)
# ════════════════════════════════════════════════════════════════════
# Flow per agent:
#   1. Ambil normalized_query khusus agent ini dari state
#   2. Hybrid Retrieve (keyword + vector) via tool_calling
#   3. Result Evaluation (confidence check)
#   4. If Retrieve Not Enough → Retrieve More (increase k)
#   5. Return AgentResult dengan source label
#
# Perbedaan antar agent:
#   - Target collection berbeda (faqs / doctors / hospitals)
#   - Normalized query berbeda (dari analyze_query, sudah per-intent)
#   - Hasil evaluation criteria bisa berbeda (threshold, min hits)
#
# PENTING: rerank_hybrid_matches=True sudah dihidupkan di retriever level.
# Tidak perlu double ranking manual di sini.

import json
from langchain_core.messages import AIMessage
from agen.Schema import RAGState
from agen.tool_calling import retrieve_faq, retrieve_doctor, retrieve_hospital

"""
Setiap agent node mengikuti pattern yang sama:
1. Ambil normalized_query dari state (per-intent, bukan query global)
2. Panggil tool retrieval (hybrid search, adaptive k)
3. Parse hasil dan hitung confidence
4. Return ke state sebagai agent_results (append-style)

Agent nodes TIDAK melakukan ranking ulang karena:
- rerank_hybrid_matches=True sudah aktif di Typesense
- Ranking fusion sudah ditangani oleh Typesense hybrid search
- Double ranking manual hanya menambah latency tanpa manfaat
"""


def _parse_retrieval_result(raw_json: str) -> dict:
    """Parse JSON string dari tool retrieval menjadi dict.

    Return dict dengan keys: source, hits, confidence, total_found
    """
    try:
        return json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return {
            "source": "unknown",
            "hits": [],
            "confidence": 0.0,
            "total_found": 0,
        }


def faq_agent_node(state: RAGState) -> dict:
    """FAQ Agent: retrieve dari FAQ collection.

    Menggunakan normalized_query khusus FAQ dari analyze_query.
    Contoh: jika user bertanya "dokter psikolog anak",
    FAQ agent akan search dengan "apa itu psikolog anak, layanan psikolog anak"
    sementara Doctor agent search dengan "dokter spesialis psikologi anak".
    """
    # Ambil query khusus FAQ, fallback ke user_query
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("faq", state["user_query"])

    # Retrieve via tool (sudah ada adaptive retrieval di dalamnya)
    raw_result = retrieve_faq.invoke(query)
    parsed = _parse_retrieval_result(raw_result)

    agent_result = {
        "agent_name": "faq",
        "source": "FAQ Collection",
        "results": parsed.get("hits", []),
        "confidence": parsed.get("confidence", 0.0),
        "normalized_query": query,
    }

    return {
        "agent_results": [agent_result],
        "messages": [AIMessage(content=(
            f"[FAQ Agent] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"confidence={parsed.get('confidence', 0.0):.4f} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }


def doctor_agent_node(state: RAGState) -> dict:
    """Doctor Agent: retrieve dari Doctor collection.

    Menggunakan normalized_query khusus Doctor dari analyze_query.
    Query difokuskan ke nama dokter, spesialisasi, sub-spesialisasi.
    """
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("doctor", state["user_query"])

    raw_result = retrieve_doctor.invoke(query)
    parsed = _parse_retrieval_result(raw_result)

    agent_result = {
        "agent_name": "doctor",
        "source": "Doctor Collection",
        "results": parsed.get("hits", []),
        "confidence": parsed.get("confidence", 0.0),
        "normalized_query": query,
    }

    return {
        "agent_results": [agent_result],
        "messages": [AIMessage(content=(
            f"[Doctor Agent] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"confidence={parsed.get('confidence', 0.0):.4f} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }


def hospital_agent_node(state: RAGState) -> dict:
    """Hospital Agent: retrieve dari Hospital collection.

    Menggunakan normalized_query khusus Hospital dari analyze_query.
    Query difokuskan ke nama RS, alias, kota, alamat.
    """
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("hospital", state["user_query"])

    raw_result = retrieve_hospital.invoke(query)
    parsed = _parse_retrieval_result(raw_result)

    agent_result = {
        "agent_name": "hospital",
        "source": "Hospital Collection",
        "results": parsed.get("hits", []),
        "confidence": parsed.get("confidence", 0.0),
        "normalized_query": query,
    }

    return {
        "agent_results": [agent_result],
        "messages": [AIMessage(content=(
            f"[Hospital Agent] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"confidence={parsed.get('confidence', 0.0):.4f} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }
