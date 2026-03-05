"""
FAQ Tools — Typesense Retrieval untuk FAQ Collection.

RULE: Tidak ada LLM di sini. Hanya search Typesense + formatting hasil.
"""

import json
from langchain.tools import tool
from retriever import TypesenseRetriever, simplify_hits


faq_retriever = TypesenseRetriever(
    collection_name="faqs",
    query_by="prompt,completion",
    k=10,
)


@tool
def retrieve_faq(query: str) -> str:
    """Retrieve 10 FAQ documents dari Typesense collection 'faqs'.
    Hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = faq_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "FAQ Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)
