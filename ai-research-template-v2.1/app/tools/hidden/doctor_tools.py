"""
Doctor Tools — Typesense Retrieval untuk Doctor Collection.

RULE: Tidak ada LLM di sini. Hanya search Typesense + formatting hasil.
"""

import json
from langchain.tools import tool
from retriever import TypesenseRetriever, simplify_hits


doctor_retriever = TypesenseRetriever(
    collection_name="doctors",
    query_by="name,specialization_name,sub_specialization_name,hospital_names",
    k=10,
)


@tool
def retrieve_doctor(query: str) -> str:
    """Retrieve 10 Doctor documents dari Typesense collection 'doctors'.
    Hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = doctor_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "Doctor Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)
