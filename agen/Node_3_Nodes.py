"""
Node 3: Retrieval Nodes (FAQ / Doctor / Hospital) — Simplified

Flow per node:
  1. Ambil normalized_query khusus node ini dari state
  2. Retrieve 10 data via tool_calling (hybrid search)
  3. Return hasil langsung ke node_results

Tidak ada evaluation loop, confidence check, atau adaptive retrieval.
Langsung ambil 10 data dan kirim ke generate answer.
"""

import json
from langchain_core.messages import AIMessage
from agen.Schema import RAGState
from agen.tool_calling import retrieve_faq, retrieve_doctor, retrieve_hospital


def parse_retrieval_result(raw_json: str) -> dict:
    """Parse JSON string dari tool retrieval menjadi dict."""
    try:
        return json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return {
            "source": "unknown",
            "hits": [],
            "total_found": 0,
        }


def faq_node(state: RAGState) -> dict:
    """FAQ node: retrieve 10 data dari FAQ collection."""
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("faq", state["user_query"])

    raw_result = retrieve_faq.invoke(query)
    parsed = parse_retrieval_result(raw_result)

    node_result = {
        "node_name": "faq",
        "source": "FAQ Collection",
        "results": parsed.get("hits", []),
        "normalized_query": query,
    }

    return {
        "node_results": [node_result],
        "messages": [AIMessage(content=(
            f"[FAQ Node] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }


def doctor_node(state: RAGState) -> dict:
    """Doctor node: retrieve 10 data dari Doctor collection."""
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("doctor", state["user_query"])

    raw_result = retrieve_doctor.invoke(query)
    parsed = parse_retrieval_result(raw_result)

    node_result = {
        "node_name": "doctor",
        "source": "Doctor Collection",
        "results": parsed.get("hits", []),
        "normalized_query": query,
    }

    return {
        "node_results": [node_result],
        "messages": [AIMessage(content=(
            f"[Doctor Node] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }


def hospital_node(state: RAGState) -> dict:
    """Hospital node: retrieve 10 data dari Hospital collection."""
    norm_queries = state.get("normalized_queries", {})
    query = norm_queries.get("hospital", state["user_query"])

    raw_result = retrieve_hospital.invoke(query)
    parsed = parse_retrieval_result(raw_result)

    node_result = {
        "node_name": "hospital",
        "source": "Hospital Collection",
        "results": parsed.get("hits", []),
        "normalized_query": query,
    }

    return {
        "node_results": [node_result],
        "messages": [AIMessage(content=(
            f"[Hospital Node] query='{query}' | "
            f"hits={len(parsed.get('hits', []))} | "
            f"total_found={parsed.get('total_found', 0)}"
        ))],
    }
