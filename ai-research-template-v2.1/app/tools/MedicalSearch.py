"""
Medical Search Tools — Typesense Retrieval untuk semua Collection.

RULE: Tidak ada LLM di sini. Hanya search Typesense + formatting hasil.
"""

import json
from retriever import TypesenseRetriever, simplify_hits

from app.schemas.ChatbotSchema import RAGState
from langchain_core.messages import AIMessage


# ── Utility helpers (didefinisikan di sini untuk menghindari circular import) ──

def parse_retrieval(raw_json: str) -> dict:
    """Parse JSON string dari tool retrieval."""
    try:
        return json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return {"source": "unknown", "hits": [], "total_found": 0, "thread_id": None}


def extract_thread_id(parsed: dict, fallback_thread_id=None):
    """Ambil thread_id dari payload retrieval atau fallback ke hit pertama."""
    thread_id = parsed.get("thread_id")
    if thread_id is not None:
        return thread_id

    hits = parsed.get("hits", [])
    if hits:
        return hits[0].get("thread_id")

    return fallback_thread_id


# ── Tool Classes ──

class DoctorTools:
    """Retrieval tool untuk Doctor Collection."""

    def __init__(self):
        self.retriever = TypesenseRetriever(
            collection_name="doctors",
            query_by="name,specialization_name,sub_specialization_name,hospital_names",
            k=10,
        )


    def faq_node(state: RAGState) -> dict:
        """Retrieve data dari FAQ collection."""
        query = state.get("normalized_query", state["user_text"])
        parsed = parse_retrieval(faqTools.retrieve_faq(query))
        thread_id = extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember": "Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "faq",
                "source": "FAQ Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
            }],
            "messages": [AIMessage(content=f"[FAQ] hits={len(parsed.get('hits', []))}")],
        }


    def retrieve_doctor(self, query: str) -> str:
        """Retrieve 10 Doctor documents dari Typesense collection 'doctors'.
        Hybrid search (keyword + vector), langsung ambil 10 data.
        """
        raw = self.retriever.search(query, mode="hybrid", alpha=0.5)
        hits = simplify_hits(raw)

        result = {
            "source": "Doctor Collection",
            "hits": hits,
            "total_found": raw.get("found", len(hits)),
        }
        return json.dumps(result, ensure_ascii=False)


class FaqTools:
    """Retrieval tool untuk FAQ Collection."""

    def __init__(self):
        self.retriever = TypesenseRetriever(
            collection_name="faqs",
            query_by="prompt,completion",
            k=10,
        )

    def doctor_node(state: RAGState) -> dict:
        """Retrieve data dari Doctor collection."""
        query = state.get("normalized_query", state["user_text"])
        parsed = parse_retrieval(doctorTools.retrieve_doctor(query))
        thread_id = extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember": "Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "doctor",
                "source": "Doctor Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
            }],
            "messages": [AIMessage(content=f"[Doctor] hits={len(parsed.get('hits', []))}")],
        }


    def retrieve_faq(self, query: str) -> str:
        """Retrieve 10 FAQ documents dari Typesense collection 'faqs'.
        Hybrid search (keyword + vector), langsung ambil 10 data.
        """
        raw = self.retriever.search(query, mode="hybrid", alpha=0.5)
        hits = simplify_hits(raw)

        result = {
            "source": "FAQ Collection",
            "hits": hits,
            "total_found": raw.get("found", len(hits)),
        }
        return json.dumps(result, ensure_ascii=False)


class HospitalTools:
    """Retrieval tool untuk Hospital Collection."""

    def __init__(self):
        self.retriever = TypesenseRetriever(
            collection_name="hospitals",
            query_by="hospital,alias,city,address,province",
            k=10,
        )

    def hospital_node(state: RAGState) -> dict:
        """Retrieve data dari Hospital collection."""
        query = state.get("normalized_query", state["user_text"])
        parsed = parse_retrieval(hospitalTools.retrieve_hospital(query))
        thread_id = extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember": "Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "hospital",
                "source": "Hospital Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
            }],
            "messages": [AIMessage(content=f"[Hospital] hits={len(parsed.get('hits', []))}")],
        }

    def retrieve_hospital(self, query: str) -> str:
        """Retrieve 10 Hospital documents dari Typesense collection 'hospitals'.
        Hybrid search (keyword + vector), langsung ambil 10 data.
        """
        raw = self.retriever.search(query, mode="hybrid", alpha=0.5)
        hits = simplify_hits(raw)

        result = {
            "source": "Hospital Collection",
            "hits": hits,
            "total_found": raw.get("found", len(hits)),
        }
        return json.dumps(result, ensure_ascii=False)


# instances
doctorTools = DoctorTools()
faqTools = FaqTools()
hospitalTools = HospitalTools()

# node aliases (digunakan oleh ChatbotController.setup)
faq_node = DoctorTools.faq_node
doctor_node = FaqTools.doctor_node
hospital_node = HospitalTools.hospital_node
