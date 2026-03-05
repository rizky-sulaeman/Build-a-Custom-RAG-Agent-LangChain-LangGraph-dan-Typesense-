
# Tool Calling — Real Typesense Retrieval (Simplified)
# Setiap tool langsung retrieve 10 dokumen dari collection masing-masing.
# Tidak ada evaluation loop, confidence check, atau adaptive retrieval.

import json
from langchain.tools import tool
from retriever import TypesenseRetriever, simplify_hits

"""
Tool retrieval menggunakan TypesenseRetriever (hybrid search) ke collection Typesense.
Masing-masing tool menarget collection yang berbeda:
- retrieve_faq → collection "faqs", search di field "prompt,completion"
- retrieve_doctor → collection "doctors", search di field "name,specialization_name,sub_specialization_name,hospital_names"
- retrieve_hospital → collection "hospitals", search di field "hospital,alias,city,address,province"

Setiap tool langsung ambil 10 data, return JSON string dari hits.
"""

#  Retriever instances (singleton per collection) 

faq_retriever = TypesenseRetriever(
    collection_name="faqs",
    query_by="prompt,completion",
    k=10,
)

doctor_retriever = TypesenseRetriever(
    collection_name="doctors",
    query_by="name,specialization_name,sub_specialization_name,hospital_names",
    k=10,
)

hospital_retriever = TypesenseRetriever(
    collection_name="hospitals",
    query_by="hospital,alias,city,address,province",
    k=10,
)


#  Retrieval Tools 


@tool
def retrieve_faq(query: str) -> str:
    """Retrieve 10 FAQ documents dari Typesense collection 'faqs'.
    Melakukan hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = faq_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "FAQ Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)


@tool
def retrieve_doctor(query: str) -> str:
    """Retrieve 10 Doctor documents dari Typesense collection 'doctors'.
    Melakukan hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = doctor_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "Doctor Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)


@tool
def retrieve_hospital(query: str) -> str:
    """Retrieve 10 Hospital documents dari Typesense collection 'hospitals'.
    Melakukan hybrid search (keyword + vector), langsung ambil 10 data.
    """
    raw = hospital_retriever.search(query, mode="hybrid", k=10, alpha=0.5)
    hits = simplify_hits(raw)

    result = {
        "source": "Hospital Collection",
        "hits": hits,
        "total_found": raw.get("found", len(hits)),
    }
    return json.dumps(result, ensure_ascii=False)