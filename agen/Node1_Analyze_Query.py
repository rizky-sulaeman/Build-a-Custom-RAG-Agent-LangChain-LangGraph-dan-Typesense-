"""
Node 1: Analyze Query (Simplified)

Flow:
   1. Selalu panggil LLM untuk analisis query
   2. LLM menentukan: intent, normalized query per-intent, entities
   3. Jika tidak ada intent relevan → is_relevant=False
   4. Output langsung dipakai untuk routing ke retrieval nodes

NOTE: Tidak ada keyword filter manual, tidak ada hardcode response.
      Semua keputusan dibuat oleh LLM.
"""

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agen.Schema import QueryAnalysis, RAGState
from agen.model_config import ana_model


#  System prompt untuk analisis query 

ANALYZE_SYSTEM_PROMPT = """\
You analyze user queries for Siloam Hospitals.

Read the user's question, understand what they are trying to find, and return the result using the required structured schema.

Guidelines:

1. Normalization & Typo Fixing
Correct all typos, misspellings, slang, and informal abbreviations.
This includes proper nouns such as the hospital brand and city names.

Examples of required corrections:
- "Siliam", "Siolam", "Siloaam", "Selam", "Siloem", "silom" → "Siloam"
- Fix obvious typos such as "loksi", "adlah", "spesalis", etc.

All values in normalized_queries and entities must contain the corrected form, not the original typo.

2. Multi-Intent Handling
A single question may contain more than one intent.
If multiple intents are present, rewrite the query separately for each intent.

3. normalized_queries
Must be an object/dictionary (not a list).
Each key represents an intent.
Each value is the rewritten query tailored to that intent, already fully normalized.

Intent categories:
- faq → general information or procedures.
- doctor → doctor name or medical specialization.
- hospital → hospital name, branch, or city.

4. entities
Must be an object/dictionary.
Use an empty string "" if a value is missing (do not use null).
All values must already be normalized.

5. Relevance
If the query is NOT related to healthcare, hospitals, doctors, or medical services at all,
return intents as ["no_relevant"] with empty normalized_queries and entities.
Examples of non-relevant queries: "siapa presiden Indonesia", "berapa harga iPhone", "cuaca hari ini"

Return the output strictly following the expected schema.
"""


def analyze_query(state: RAGState) -> dict:
    """Node 1: Analyze user query — LLM-based analysis.

    Selalu memanggil LLM untuk:
    - Intent detection (faq/doctor/hospital atau tidak relevan)
    - Query normalization & rewriting per-intent
    - Entity extraction
    """

    user_query = state["user_query"]

    #  Panggil LLM dengan structured output 
    structured_model = ana_model.with_structured_output(QueryAnalysis, method="json_mode")
    analysis = structured_model.invoke([
        SystemMessage(content=ANALYZE_SYSTEM_PROMPT),
        HumanMessage(content=user_query),
    ])

    intents = analysis.intents or ["no_relevant"]
    norm_queries = analysis.normalized_queries or {}
    entities = analysis.entities or {}

    # Fallback: pastikan setiap intent domain punya query
    for intent in intents:
        if intent != "no_relevant" and intent not in norm_queries:
            norm_queries[intent] = user_query

    return {
        "normalized_queries": norm_queries,
        "intents": intents,
        "entities": entities,
        "analysis_reasoning": analysis.reasoning,
        "messages": [AIMessage(content=(
            f"[AnalyzeQuery] intents={intents} | "
            f"entities={entities} | normalized_queries={norm_queries}"
        ))],
    }
