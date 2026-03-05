"""
Medical Search Tools — Typesense Retrieval untuk semua Collection.

RULE: Tidak ada LLM di sini. Hanya search Typesense + formatting hasil.
"""

import json
from retriever import TypesenseRetriever, simplify_hits


class DoctorTools:
    """Retrieval tool untuk Doctor Collection."""

    def __init__(self):
        self.retriever = TypesenseRetriever(
            collection_name="doctors",
            query_by="name,specialization_name,sub_specialization_name,hospital_names",
            k=10,
        )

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


# Singleton instances
doctorTools = DoctorTools()
faqTools = FaqTools()
hospitalTools = HospitalTools()
