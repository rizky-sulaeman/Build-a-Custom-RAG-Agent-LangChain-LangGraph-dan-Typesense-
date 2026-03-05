"""
Node 2: Routing (Simplified — No LLM)

Tugas:
    - Route ke retrieval nodes berdasarkan intents dari analyze_query
    - Tidak ada LLM call — routing murni berdasarkan intent yang sudah ditentukan LLM di Node 1
    - Mendukung multi-intent: bisa fan-out ke multiple nodes secara paralel

Flow:
    analyze_query → route_after_analyze (conditional edge)
        → intents == ["no_relevant"] → langsung ke generate_answer
        → intents berisi faq/doctor/hospital → routing_node (passthrough)
            → route_to_nodes (conditional edge, fan-out ke retrieval nodes)
"""

from typing import List
from agen.Schema import RAGState


def route_after_analyze(state: RAGState) -> str:
    """Conditional edge setelah analyze_query.

    Jika intents == ["no_relevant"] → langsung ke generate_answer
    Jika intents berisi faq/doctor/hospital → ke routing_node
    """
    intents = state.get("intents", [])
    if intents == ["no_relevant"]:
        return "generate_answer"
    return "routing_node"


def routing_passthrough(state: RAGState) -> dict:
    """Pass-through node — tidak melakukan apa-apa, hanya junction untuk fan-out."""
    return {}


def route_to_nodes(state: RAGState) -> List[str]:
    """Conditional edge: routing ke retrieval nodes berdasarkan intents.

    Langsung pakai intents dari analyze_query tanpa orchestrator LLM.
    Mapping:
        "faq"      → "faq_node"
        "doctor"   → "doctor_node"
        "hospital" → "hospital_node"
    """
    intents = state.get("intents", [])
    node_map = {
        "faq": "faq_node",
        "doctor": "doctor_node",
        "hospital": "hospital_node",
    }

    nodes = [node_map[i] for i in intents if i in node_map]
    return nodes if nodes else ["faq_node"]  # Fallback
