"""
Analyze Query Service — LLM #1

Satu-satunya tempat LLM dipanggil untuk analisis query.
Tugas: needs_data detection, normalisasi, entity extraction.

SIMPLIFIED INTENT:
- needs_data: True  → perlu retrieve data dari collection
- needs_data: False → jawab langsung (instant response / no relevant)

Catatan:
- collection menyimpan topik pertanyaan (doctor/hospital/faq) jika relevan,
  meskipun needs_data=False karena jawaban sudah ada di history.
- collection=None hanya untuk pertanyaan yang memang tidak relevan.

RULE: LLM hanya boleh ada di service, TIDAK di tools/controller/routes.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.schemas.ChatbotSchema import textAnalysis, RAGState
from app.utils.token_tracker import extract_token_usage
from core.BaseAgent import BaseAgent

# Model untuk analyze query (bisa di-override via env)
ANA_MODEL_NAME = os.getenv("ANA_MODEL", os.getenv("AGENT_MODEL", "gpt-oss:120b-cloud"))
ana_model = init_chat_model(ANA_MODEL_NAME, temperature=0, model_provider="ollama")


ANALYZE_SYSTEM_PROMPT = """\
You analyze user queries for Siloam Hospitals.

Read the user's question AND the conversation context below.
Then return the result using the required structured schema.

 CONVERSATION SUMMARY (from earlier turns) 
{conversation_summary}
 END OF SUMMARY 

 HISTORICAL SUMMARIES (older condensed context) 
{summary_history}
 END OF HISTORICAL SUMMARIES 

 RECENT CONVERSATION HISTORY 
{conversation_history}
 END OF HISTORY 

Guidelines:

1. Normalization & Typo Fixing
Correct all typos, misspellings, slang, and informal abbreviations.
This includes proper nouns such as the hospital and city names.

Examples of required corrections:
- "Siliam", "Siolam", "Siloaam", "Selam", "Siloem", "silom" → "Siloam"
- Fix obvious typos such as "loksi", "adlah", "spesalis", etc.

The normalized_query MUST contain the corrected form, not the original typo.

2. needs_data Decision (CORE LOGIC)
Determine whether the user's question requires data retrieval from a collection.

needs_data = True when:
- The user asks about a specific doctor, specialist, or medical personnel → collection: "doctor"
- The user asks about a specific hospital, branch, city, or location → collection: "hospital"
- The user asks about procedures, services, facilities, costs, insurance, statistics → collection: "faq"
- The information is NOT available in the conversation history

needs_data = False when:
- The answer is already available in the conversation history (direct answer from context)
- The question is NOT related to healthcare, hospitals, doctors, or medical services at all
  (e.g., "siapa presiden Indonesia", "berapa harga iPhone", "cuaca hari ini")
- The user rephrases a question already answered in history
- The user asks for clarification about information already mentioned in history

When needs_data = False:
- Keep collection filled with the question topic if it is still about doctor, hospital, or faq.
- Set collection = null only if the question is truly outside the supported healthcare scope.
- Fill the `instant_response` field with:
  * The answer from conversation history (if available), OR
  * A polite response saying you can only help with Siloam healthcare topics (if not relevant)
- Answer in the same language as the user's question

3. collection
Use one of: "doctor", "hospital", "faq", or null.
- faq → general information, procedures, services, statistics about Siloam
- doctor → doctor name or medical specialization
- hospital → hospital name, branch, or city location
- null → only for questions outside the supported healthcare scope

4. normalized_query
Always fill this field regardless of needs_data value.
This is a single string containing the normalized, typo-fixed version of the user's query.

5. entities
Must be an object/dictionary.
Use an empty string "" if a value is missing (do not use null).
All values must already be normalized.

Examples:

Example 1 - needs_data=True:
User: "dokter andi praktik dimana"
→ needs_data: true, collection: "doctor", normalized_query: "dokter Andi praktik di mana"

Example 2 - needs_data=False (from history):
History: "AI: dr. Achmad Triadi Setiawan, SpJP adalah dokter spesialis Kardiologi"
User: "spesialis apa dia?"
→ needs_data: false, collection: "doctor", instant_response: "dr. Achmad Triadi Setiawan, SpJP adalah dokter spesialis Kardiologi (Jantung) atau Spesialis Jantung dan Pembuluh Darah."

Example 3 - needs_data=False (not relevant):
User: "siapa presiden indonesia"
→ needs_data: false, collection: null, instant_response: "Maaf, saya hanya bisa membantu untuk informasi seputar Siloam Hospitals seperti layanan, dokter, atau rumah sakit."

Return the output strictly following the expected schema.
"""

NO_HISTORY_PROMPT = """\
You analyze user queries for Siloam Hospitals.

Read the user's question, understand what they are trying to find, and return the result using the required structured schema.

Guidelines:

1. Normalization & Typo Fixing
Correct all typos, misspellings, slang, and informal abbreviations.
This includes proper nouns such as the hospital brand and city names.

Examples of required corrections:
- "Siliam", "Siolam", "Siloaam", "Selam", "Siloem", "silom" → "Siloam"
- Fix obvious typos such as "loksi", "adlah", "spesalis", etc.

The normalized_query MUST contain the corrected form, not the original typo.

2. needs_data Decision (CORE LOGIC)
Determine whether the user's question requires data retrieval from a collection.

needs_data = True when:
- The user asks about a specific doctor, specialist, or medical personnel → collection: "doctor"
- The user asks about a specific hospital, branch, city, or location → collection: "hospital"
- The user asks about procedures, services, facilities, costs, insurance, statistics → collection: "faq"

needs_data = False when:
- The question is NOT related to healthcare, hospitals, doctors, or medical services at all
  (e.g., "siapa presiden Indonesia", "berapa harga iPhone", "cuaca hari ini")

When needs_data = False:
- Set collection = null because the question is outside the supported healthcare scope.
- Fill instant_response with a polite response saying you can only help with Siloam healthcare topics
- Answer in the same language as the user's question

IMPORTANT: Questions about Siloam statistics, patient numbers, or general hospital information 
should be needs_data=True with collection="faq", NOT needs_data=False.

3. collection
Use one of: "doctor", "hospital", "faq", or null.
- faq → general information, procedures, services, statistics about Siloam
- doctor → doctor name or medical specialization
- hospital → hospital name, branch, or city location
- null → only for questions outside the supported healthcare scope

4. normalized_query
Always fill this field regardless of needs_data value.
This is a single string containing the normalized, typo-fixed version of the user's query.

5. entities
Must be an object/dictionary.
Use an empty string "" if a value is missing (do not use null).
All values must already be normalized.

Return the output strictly following the expected schema.
"""


def build_conversation_history(messages: list) -> str:
    """
    Hanya ambil pesan HumanMessage dan AIMessage yang jelas
    (bukan log internal seperti [AnalyzeQuery], intent [FAQ], dll),
    lalu format jadi teks yang mudah dibaca untuk dimasukkan ke prompt LLM.
    """
    if not messages:
        return ""

    lines = []
    for msg in messages:
        # Skip pesan internal/log (ditandai dengan prefix '[')
        if isinstance(msg, AIMessage):
            content = msg.content or ""
            if content.startswith("["):
                continue  # Skip log internal seperti [AnalyzeQuery], etc.
            lines.append(f"AI: {content}")
        elif isinstance(msg, HumanMessage):
            content = msg.content or ""
            lines.append(f"User: {content}")

    return "\n".join(lines) if lines else ""


def build_summary_history_context(summary_history: list, keep_last: int = 3) -> str:
    """Format histori summary lama agar tetap bisa dipakai model bila diperlukan."""
    if not summary_history:
        return "(Belum ada historical summaries)"

    selected = summary_history[-keep_last:]
    lines = [f"[{idx}] {item}" for idx, item in enumerate(selected, 1) if item]
    return "\n".join(lines) if lines else "(Belum ada historical summaries)"


class AnalyzeQueryService(BaseAgent):
    """Service untuk analisis query user menggunakan LLM.

    Simplified intent: hanya needs_data (bool) + collection (str/None).
    
    Flow:
    - needs_data=True  → routing ke collection node → retrieve → generate answer
    - needs_data=False → instant response (dari history / polite rejection)
    """

    def __init__(self):
        self.model = ana_model
        self.system_prompt_with_history = ANALYZE_SYSTEM_PROMPT
        self.system_prompt_no_history = NO_HISTORY_PROMPT

    async def __call__(self, state: RAGState) -> dict:
        """Node: Analyze user query — full LLM-based analysis.

        Flow:
        1. Cek apakah ada conversation history yang ada di state["messages"]
        2. Jika ada history → kirim ke LLM untuk needs_data detection + analysis
        3. Jika tidak ada history → kirim ke LLM untuk analysis biasa
        """
        user_text = state["user_text"]
        messages = state.get("messages", [])

        # Build conversation context
        conversation_history = build_conversation_history(messages)
        summary = state.get("summary", "")
        summary_history = state.get("summary_history", [])
        has_history = bool(conversation_history.strip()) or bool(summary.strip())

        # Pilih prompt berdasarkan adanya history atau summary
        if has_history:
            system_prompt = self.system_prompt_with_history.format(
                conversation_summary=summary or "(Belum ada summary)",
                summary_history=build_summary_history_context(summary_history),
                conversation_history=conversation_history or "(Belum ada history terbaru)",
            )
        else:
            system_prompt = self.system_prompt_no_history

        structured_model = self.model.with_structured_output(textAnalysis, method="json_mode")
        analysis = await structured_model.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_text),
        ])
    
        needs_data = analysis.needs_data
        collection = analysis.collection
        normalized_query = analysis.normalized_query or user_text
        entities = analysis.entities or {}
        instant_response = analysis.instant_response or ""

        # Validasi: jika pertanyaan relevan tapi collection kosong, fallback ke "faq"
        is_supported_topic = any(
            keyword in normalized_query.lower()
            for keyword in ["siloam", "dokter", "rumah sakit", "hospital", "asuransi", "bpjs", "layanan"]
        )

        if is_supported_topic and not collection:
            collection = "faq"

        # Validasi: collection harus salah satu dari yang valid
        valid_collections = {"doctor", "hospital", "faq"}
        if collection and collection not in valid_collections:
            collection = "faq"

        log_content = (
            f"[AnalyzeQuery] needs_data={needs_data} | collection={collection} | "
            f"normalized_query={normalized_query} | "
            f"entities={entities} | "
            f"has_history={has_history} | "
            f"instant_response={'yes' if instant_response else 'no'}"
        )

        # Track token usage dari LLM call
        # Catatan: with_structured_output mungkin tidak mengembalikan metadata token
        # di semua provider, sehingga bisa 0. Token tracking utama ada di generate_answer.
        token_usage = extract_token_usage(analysis)
        current_input = state.get("total_input_tokens", 0)
        current_output = state.get("total_output_tokens", 0)

        return {
            "needs_data": needs_data,
            "collection": collection,
            "normalized_query": normalized_query,
            "entities": entities,
            "analysis_reasoning": analysis.reasoning,
            "instant_response": instant_response,
            "total_input_tokens": current_input + token_usage.input_tokens,
            "total_output_tokens": current_output + token_usage.output_tokens,
            "messages": [
                HumanMessage(content=user_text),
                AIMessage(content=log_content),
            ],
        }


analyzeQueryService = AnalyzeQueryService()


async def analyze_query(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback existing."""
    return await analyzeQueryService(state)
