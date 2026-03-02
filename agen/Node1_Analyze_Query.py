# Node 1: Analyze Query (Lightweight Decision Layer)
# ════════════════════════════════════════════════════════════════════
# Flow:
#   1. Cek apakah query relevan dengan domain (FAQ/Doctor/Hospital) — tanpa model
#   2. Jika RELEVAN → panggil model untuk normalize & rewrite + multi-intent extraction
#   3. Jika TIDAK RELEVAN → panggil model hanya untuk polite rejection
#   4. Intermediate Reasoning → decide: direct answer atau ke Orchestrator
#
# PENTING: Model untuk normalisasi hanya dipanggil jika query relevan domain.

import re
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agen.Schema import QueryAnalysis, RAGState
from agen.model_config import lightweight_model

"""
Node pertama dalam workflow RAG multi-agent: Analyze Query.

Mekanisme:
1. Keyword-based pre-filter (tanpa model) untuk deteksi awal relevansi.
2. Jika lolos pre-filter → panggil model untuk:
   - Normalisasi & Rewriting per-intent (query berbeda untuk setiap collection)
   - Multi-intent detection (satu query bisa punya >1 intent aktif)
   - Entity extraction (kota, spesialisasi, nama RS, dll)
3. Jika tidak lolos → panggil model hanya untuk generate jawaban sopan.

Output ke state:
- normalized_queries: dict mapping intent → query khusus collection tersebut
- intents: list intent aktif (bisa multi)
- entities: dict entitas yang diekstrak
- is_relevant / needs_orchestrator / direct_answer
"""

# ── Keywords untuk pre-filter domain (tanpa model) ─────────────────

_FAQ_KEYWORDS = {
    "bpjs", "daftar", "rawat", "jalan", "inap", "konsultasi", "online",
    "biaya", "tarif", "harga", "jam", "operasional", "buka", "tutut",
    "fasilitas", "layanan", "asuransi", "prosedur", "pendaftaran",
    "telekonsultasi", "teleconsultation", "jadwal", "kamar", "igd",
    "ugd", "gawat darurat", "ambulans", "vaksin", "lab", "laboratorium",
    "radiologi", "mri", "ct scan", "rontgen", "farmasi", "apotek",
    "medical check up", "mcu", "rehab", "rehabilitasi", "fisioterapi",
    "persyaratan", "syarat", "dokumen", "rujukan", "cara", "bagaimana",
    "apa itu", "apakah", "berapa", "kapan",
}

_DOCTOR_KEYWORDS = {
    "dokter", "doctor", "dr", "spesialis", "specialist",
    "jantung", "cardiology", "anak", "pediatric", "kulit",
    "mata", "gigi", "bedah", "saraf", "neurolog", "penyakit dalam",
    "internist", "obgyn", "obstetri", "ginekologi", "kandungan",
    "ortopedi", "urologi", "paru", "tht", "psikiater", "psikolog",
    "onkologi", "dermatolog", "subspesialisasi", "jadwal dokter",
    "praktik", "praktek",
}

_HOSPITAL_KEYWORDS = {
    "rumah sakit", "rs", "hospital", "siloam", "lokasi", "alamat",
    "cabang", "address", "branch", "klinik", "clinic",
    "kota", "provinsi", "daerah", "terdekat", "dekat",
}


def _pre_filter_relevance(query: str) -> dict:
    """Pre-filter tanpa model: cek apakah query mengandung keyword domain.

    Return dict:
      - is_relevant: bool
      - detected_intents: list of intent strings
    """
    q_lower = query.lower()
    detected = []

    faq_match = any(kw in q_lower for kw in _FAQ_KEYWORDS)
    doctor_match = any(kw in q_lower for kw in _DOCTOR_KEYWORDS)
    hospital_match = any(kw in q_lower for kw in _HOSPITAL_KEYWORDS)

    if faq_match:
        detected.append("faq")
    if doctor_match:
        detected.append("doctor")
    if hospital_match:
        detected.append("hospital")

    return {
        "is_relevant": len(detected) > 0,
        "detected_intents": detected,
    }


# ── System prompt (hanya dipanggil jika query relevan) ──────────────

ANALYZE_SYSTEM_PROMPT = """\
You are a healthcare query analyzer for Siloam Hospitals information system.
Analyze the user's question and produce a structured analysis.

IMPORTANT RULES:
1. Fix any typos or misspellings in the user's query (e.g. "Siliam" → "Siloam").
2. A single query can have MULTIPLE intents. For example:
   "dokter psikolog anak" → intents: ["faq", "doctor"]
   "dokter jantung di RS Siloam Yogyakarta" → intents: ["doctor", "hospital"]
   "Jam buka RS Harapan Bunda" → intents: ["hospital"]
   "Bagaimana cara daftar rawat jalan?" → intents: ["faq"]

3. normalized_queries MUST be a JSON OBJECT (dict), NOT a list.
   Each key is an intent name, each value is the rewritten query for that collection.
   Example: {{"hospital": "lokasi Siloam Hospitals", "doctor": "dokter di Siloam"}}
   WRONG: ["lokasi Siloam Hospitals"]  ← this is a list, NOT allowed.

4. For EACH detected intent, provide a DIFFERENT normalized_query:
   - "faq" → focus on the informational/procedural aspect
   - "doctor" → focus on doctor name, specialization, sub-specialization
   - "hospital" → focus on hospital name, location, city

5. entities MUST be a JSON OBJECT. Use empty string "" instead of null for missing values.
   Example: {{"city": "Jakarta", "hospital_name": ""}} ← correct
   WRONG: {{"city": null}} ← null not allowed

6. Set is_relevant=true, needs_orchestrator=true, direct_answer=null

Detected hints from pre-filter: {detected_intents}

Output MUST be valid JSON matching the schema exactly."""


# ── Fallback prompt: normalisasi query saja (tanpa structured output) ──

_NORMALIZE_FALLBACK_PROMPT = """\
You are a query normalizer for Siloam Hospitals.
Fix any typos and rewrite the user's query to be clearer for searching.
Only return the corrected query text, nothing else.
If there are no typos, return the query as-is."""


def analyze_query(state: RAGState) -> dict:
    """Node 1: Analyze user query — lightweight decision layer.

    Flow:
    1. Pre-filter keyword check (tanpa model)
    2. Jika relevan → panggil lightweight_model untuk normalize + intent + entity extraction
    3. Jika tidak relevan → panggil lightweight_model untuk polite rejection saja
    """
    user_query = state["user_query"]

    # ── Step 1: Pre-filter (tanpa model) ────────────────────────────
    pre = _pre_filter_relevance(user_query)

    if not pre["is_relevant"]:
        # Query tidak relevan domain → skip orchestrator, generate direct answer
        direct_msg = [
            SystemMessage(content=(
                "Mohon maaf, pertanyaan Anda tidak terkait dengan informasi rumah sakit, dokter, atau layanan kesehatan kami. "
            )),
            HumanMessage(content=user_query),
        ]

        return {
            "normalized_queries": {},
            "intents": [],
            "entities": {},
            "analysis_reasoning": "Query tidak relevan dengan domain healthcare. Dijawab langsung tanpa retrieval.",
            "is_relevant": False,
            "needs_orchestrator": False,
            "direct_answer": direct_msg[0].content,  # Jawaban sopan langsung
            "messages": [AIMessage(content="[AnalyzeQuery] NOT RELEVANT → direct answer")],
        }

    # ── Step 2: Query relevan → panggil model untuk analisis ────────
    prompt = ANALYZE_SYSTEM_PROMPT.format(
        detected_intents=", ".join(pre["detected_intents"])
    )

    structured_model = lightweight_model.with_structured_output(QueryAnalysis)

    try:
        analysis: QueryAnalysis = structured_model.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=user_query),
        ])
    except Exception as e:
        # Structured output gagal → retry: panggil model plain untuk normalisasi query saja
        intents = pre["detected_intents"]
        try:
            norm_msg = lightweight_model.invoke([
                SystemMessage(content=_NORMALIZE_FALLBACK_PROMPT),
                HumanMessage(content=user_query),
            ])
            normalized = norm_msg.content.strip().strip('"').strip("'")
        except Exception:
            normalized = user_query  # Jika model juga gagal, pakai query asli

        norm_queries = {intent: normalized for intent in intents}
        return {
            "normalized_queries": norm_queries,
            "intents": intents,
            "entities": {},
            "analysis_reasoning": f"Fallback: structured parse failed ({type(e).__name__}). Query normalized via plain model call.",
            "is_relevant": True,
            "needs_orchestrator": True,
            "direct_answer": "",
            "messages": [AIMessage(content=(
                f"[AnalyzeQuery] PARSE FALLBACK → intents={intents} | normalized='{normalized}'"
            ))],
        }

    # Pastikan minimal ada 1 intent dari pre-filter jika model mengembalikan kosong
    intents = analysis.intents if analysis.intents else pre["detected_intents"]

    # ── Sanitize normalized_queries: harus dict(str → str) ─────────
    raw_nq = analysis.normalized_queries
    if isinstance(raw_nq, dict):
        norm_queries = {k: str(v) for k, v in raw_nq.items() if v is not None}
    elif isinstance(raw_nq, list):
        # Model salah kirim list → assign ke intent pertama yang ada
        norm_queries = {}
        for i, intent in enumerate(intents):
            if i < len(raw_nq):
                norm_queries[intent] = str(raw_nq[i])
    else:
        norm_queries = {}

    for intent in intents:
        if intent not in norm_queries:
            norm_queries[intent] = user_query  # Fallback ke query asli

    # ── Sanitize entities: buang None values ───────────────────────
    entities = {k: str(v) for k, v in (analysis.entities or {}).items() if v is not None}

    return {
        "normalized_queries": norm_queries,
        "intents": intents,
        "entities": entities,
        "analysis_reasoning": analysis.reasoning,
        "is_relevant": True,
        "needs_orchestrator": True,
        "direct_answer": "",
        "messages": [AIMessage(content=(
            f"[AnalyzeQuery] intents={intents} | "
            f"entities={analysis.entities} | "
            f"normalized_queries={norm_queries}"
        ))],
    }
