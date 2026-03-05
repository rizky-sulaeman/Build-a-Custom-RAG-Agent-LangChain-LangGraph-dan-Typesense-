"""
Hospital Tools — Typesense Retrieval untuk Hospital Collection.

RULE: Tidak ada LLM di sini. Hanya search Typesense + formatting hasil.
"""

import json
from langchain.tools import tool
from retriever import TypesenseRetriever, simplify_hits


hospital_retriever = TypesenseRetriever(
    collection_name="hospitals",
    query_by="hospital,alias,city,address,province",
    k=10,
)


@tool
def retrieve_hospital(query: str) -> str:
    """Retrieve 10 Hospital documents dari Typesense collection 'hospitals'.
    Hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = hospital_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "Hospital Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)
