"""
Analyze Query Service — LLM #1

Satu-satunya tempat LLM dipanggil untuk analisis query.
Tugas: intent detection, normalisasi, entity extraction, dan DIRECT ANSWER detection.

RULE: LLM hanya boleh ada di service, TIDAK di tools/controller/routes.

DIRECT ANSWER LOGIC 
Ketika user mengirim pertanyaan lanjutan seperti "Di mana?" atau "Dokter Rico ada di mana?",
service ini akan memeriksa conversation history (messages sebelumnya) yang ada di state.
Jika informasi yang diminta SUDAH ADA di history percakapan, LLM akan:
  1. Mendeteksi intent sebagai ["direct_answer"]
  2. Mengisi field `direct_answer` dengan jawaban langsung dari context
  3. Controller akan mem-bypass RAG dan langsung return jawaban ini ke user, tanpa perlu memanggil tools atau retrieval lagi.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.schemas.ChatbotSchema import textAnalysis, RAGState
from core.BaseAgent import BaseAgent

# Model untuk analyze query (bisa di-override via env)
ANA_MODEL_NAME = os.getenv("ANA_MODEL", os.getenv("AGENT_MODEL", "gpt-oss:120b-cloud"))
ana_model = init_chat_model(ANA_MODEL_NAME, temperature=0, model_provider="ollama")


ANALYZE_SYSTEM_PROMPT = """\
You analyze user queries for Siloam Hospitals.

Read the user's question AND the conversation history below.
Then return the result using the required structured schema.

 CONVERSATION HISTORY 
{conversation_history}
 END OF HISTORY 

Guidelines:

1. Normalization & Typo Fixing
Correct all typos, misspellings, slang, and informal abbreviations.
This includes proper nouns such as the hospital and city names.

Examples of required corrections:
- "Siliam", "Siolam", "Siloaam", "Selam", "Siloem", "silom" → "Siloam"
- Fix obvious typos such as "loksi", "adlah", "spesalis", etc.

All values in normalized_queries and entities must contain the corrected form, not the original typo.

2. DIRECT ANSWER Detection (HIGHEST PRIORITY Check this FIRST)
Before assigning any other intent, check if the user's question can be answered
DIRECTLY from the conversation history above.

A question deserves "direct_answer" intent when:
- The user rephrases a question already answered in history (e.g., "Dimana?" setelah history menyebutkan lokasi rumah sakit, atau "Spesialis apa?" setelah history menyebutkan spesialisasi dokter)
  when history already says "dr. Achmad Triadi Setiawan, SpJP adalah dokter spesialis Kardiologi (Jantung) atau Spesialis Jantung dan Pembuluh Darah."
- The user asks for clarification about information already mentioned
- The answer is explicit and clear in the conversation history

If "direct_answer" is detected:
- Set intents = ["direct_answer"]
- Fill the `direct_answer` field with the complete, concise answer extracted from history
- Answer in the same language as the user's question
- Leave entities empty or fill based on history
- Please set normalized_queries dont empty, but fill with user_text for each relevant intent (doctor, hospital, faq) as fallback, so that downstream processing can still work with normalized_queries even if direct_answer is used.
- Controller will bypass RAG and return this direct answer to the user immediately.
- ALWAYS fill `actual_intents` with the real topic intent of the question:
  * doctor  → if the question is about a doctor, specialist, or medical personnel
  * hospital → if the question is about a hospital name, branch, city, or location
  * faq     → if the question is about procedures, services, or general healthcare info
  This ensures the API response reflects the true subject matter.

Examples:
  History: "AI: dr. Achmad Triadi Setiawan, SpJP adalah dokter spesialis Kardiologi (Jantung) atau Spesialis Jantung dan Pembuluh Darah."
  User: "dr. Achmad Triadi Setiawan spesialis apa?"
  → intents: ["direct_answer"], actual_intents: ["doctor"], direct_answer: "dr. Achmad Triadi Setiawan, SpJP adalah dokter spesialis Kardiologi (Jantung) atau Spesialis Jantung dan Pembuluh Darah."

  History: "AI: Jl. Garnisun 1 No.2-3, RT.5/RW.4, Karet Semanggi, Kecamatan Setiabudi, Kota Jakarta Selatan, Daerah Khusus Ibukota Jakarta 12930"
  User: "Dimana lokasi rumah sakit MRCCC Siloam Hospitals Semanggi?"
  → intents: ["direct_answer"], actual_intents: ["hospital"], direct_answer: "Jl. Garnisun 1 No.2-3, RT.5/RW.4, Karet Semanggi, Kecamatan Setiabudi, Kota Jakarta Selatan, Daerah Khusus Ibukota Jakarta 12930"

  History: "Ada 40 Rumah Sakit modern yang terdiri dari 13 Rumah Sakit di Jabodetabek dan 27 rumah sakit yang tersebar di Jawa, Sumatera, Kalimantan, Sulawesi, serta Bali dan Nusa Tenggara."
  User: "Di mana ada lokasi Rumah Sakit Siloam?"
  → intents: ["direct_answer"], actual_intents: ["faq"], direct_answer: "Ada 40 Rumah Sakit modern yang terdiri dari 13 Rumah Sakit di Jabodetabek dan 27 rumah sakit yang tersebar di Jawa, Sumatera, Kalimantan, Sulawesi, serta Bali dan Nusa Tenggara."

3. Multi-Intent Handling (only when direct_answer is NOT applicable)
A single question may contain more than one intent.
If multiple intents are present, rewrite the query separately for each intent.

4. normalized_queries (only when NOT direct_answer)
Must be an object/dictionary (not a list).
Each key represents an intent.
Each value is the rewritten query tailored to that intent, already fully normalized.

Intent categories:
- faq → general information, procedures, services, statistics about Siloam (e.g., total patients, number of hospitals, operating hours, facilities, medical services offered, costs, insurance, etc.)
- doctor → doctor name or medical specialization.
- hospital → hospital name, branch, or city location.

5. entities
Must be an object/dictionary.
Use an empty string "" if a value is missing (do not use null).
All values must already be normalized.

6. Relevance
If the question has NO conversation history context AND is NOT related to healthcare,
hospitals, doctors, or medical services at all,
return intents as ["no_relevant"] with empty normalized_queries and entities.
Examples of non-relevant queries: "siapa presiden Indonesia", "berapa harga iPhone", "cuaca hari ini"

IMPORTANT: Questions about Siloam statistics, patient numbers, or general hospital information 
should be categorized as ["faq"], NOT ["no_relevant"].

7. actual_intents (ALWAYS required)
Regardless of whether intents is ["direct_answer"] or a normal intent,
always fill `actual_intents` with the real topic intent of the question.
This is the same as intents when NOT direct_answer.
When direct_answer IS set, derive the topic from the conversation subject.
Allowed values: ["faq"], ["doctor"], ["hospital"], ["no_relevant"], or a combination.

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

All values in normalized_queries and entities must contain the corrected form, not the original typo.

2. Multi-Intent Handling
A single question may contain more than one intent.
If multiple intents are present, rewrite the query separately for each intent.

3. normalized_queries
Must be an object/dictionary (not a list).
Each key represents an intent.
Each value is the rewritten query tailored to that intent, already fully normalized.

Intent categories:
- faq → general information, procedures, services, statistics about Siloam (e.g., total patients, number of hospitals, operating hours, facilities, medical services offered, costs, insurance, etc.)
- doctor → doctor name or medical specialization.
- hospital → hospital name, branch, or city location.

4. entities
Must be an object/dictionary.
Use an empty string "" if a value is missing (do not use null).
All values must already be normalized.

5. Relevance
If the query is NOT related to healthcare, hospitals, doctors, or medical services at all,
return intents as ["no_relevant"] with empty normalized_queries and entities.
Examples of non-relevant queries: "siapa presiden Indonesia", "berapa harga iPhone", "cuaca hari ini"

IMPORTANT: Questions about Siloam statistics, patient numbers, or general hospital information 
should be categorized as ["faq"], NOT ["no_relevant"].

Return the output strictly following the expected schema.

IMPORTANT: Always fill `actual_intents` with the real topic intent:
- Same as intents when NOT direct_answer (e.g., intents=["doctor"] → actual_intents=["doctor"])
- Derived from the question topic when direct_answer IS set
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
                continue  # Skip log internal seperti [AnalyzeQuery], [FAQ], etc.
            lines.append(f"AI: {content}") # Hanya ambil pesan AI yang bukan log internal
        elif isinstance(msg, HumanMessage): # Maksud dari HumanMessage adalah pesan dari user, sedangkan AIMessage adalah pesan dari chatbot atau sistem. Kita hanya ingin memasukkan pesan yang relevan dari user dan chatbot, bukan log internal yang dibuat untuk debugging atau analisis.
            content = msg.content or ""
            lines.append(f"User: {content}")

    return "\n".join(lines) if lines else ""


class AnalyzeQueryService(BaseAgent):
    """Service untuk analisis query user menggunakan LLM.

    Selain intent detection biasa, service ini juga mendeteksi
    apakah pertanyaan user dapat dijawab langsung dari conversation
    history (direct_answer), sehingga RAG dan tools tidak perlu dipanggil.
    """

    def __init__(self):
        self.model = ana_model
        self.system_prompt_with_history = ANALYZE_SYSTEM_PROMPT
        self.system_prompt_no_history = NO_HISTORY_PROMPT

    async def __call__(self, state: RAGState) -> dict:
        """Node: Analyze user query — full LLM-based analysis.

        Flow:
        1. Cek apakah ada conversation history yang ada di state["messages"]
        2. Jika ada history → kirim ke LLM untuk direct_answer detection + analysis
        3. Jika tidak ada history → kirim ke LLM untuk analysis biasa (tanpa direct_answer check)
        """
        user_text = state["user_text"] # Pertanyaan asli dari user, belum diubah apa pun
        messages = state.get("messages", []) # History percakapan sebelumnya, bisa kosong jika ini pertanyaan pertama user tanpa konteks apa pun

        # Build conversation history dari messages yang sudah ada
        conversation_history = build_conversation_history(messages)
        has_history = bool(conversation_history.strip()) # Cek apakah ada history (setelah di-strip whitespace, apakah masih ada teks) untuk menentukan prompt mana yang akan digunakan. Jika tidak ada history, kita gunakan prompt khusus untuk no_history yang tidak menyertakan instruksi direct_answer detection, karena direct_answer hanya relevan jika ada history untuk dibandingkan dengan pertanyaan user. Jika tidak ada history sama sekali, maka kita langsung ke analisis normal tanpa direct_answer logic.

        # Pilih prompt berdasarkan adanya history
        if has_history:
            system_prompt = self.system_prompt_with_history.format(
                conversation_history=conversation_history
            )
        else:
            system_prompt = self.system_prompt_no_history

        structured_model = self.model.with_structured_output(textAnalysis, method="json_mode")
        analysis = await structured_model.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_text),
        ])
    
        """
        maksud code dibawah ini adalah untuk menentukan nilai actual_intents berdasarkan beberapa kondisi:
        1. Jika LLM sudah mengisi actual_intents → gunakan itu langsung.
        2. Jika LLM tidak mengisi actual_intents, tapi juga tidak mendeteksi direct_answer → gunakan intents yang sudah ada (kecuali 
        "direct_answer" jika ada).
        3. Jika LLM tidak mengisi actual_intents dan mendeteksi direct_answer → ini kasus fallback, karena idealnya direct_answer harus 
        selalu diikuti dengan pengisian actual_intents yang sesuai. Namun jika LLM gagal mengisi actual_intents saat 
        terdeteksi, kita tidak bisa biarkan kosong karena itu akan membingungkan  processing. 
        Jadi kita set actual_intents ke ["no_relevant"] sebagai fallback aman, meskipun ini bukan ideal karena sebenarnya 
        kita tidak tahu topik sebenarnya tanpa actual_intents yang jelas. Ini untuk memastikan API response tetap konsisten 
        dan tidak error karena missing actual_intents.
        """
        intents = analysis.intents or ["no_relevant"]
        norm_queries = analysis.normalized_queries or {}
        entities = analysis.entities or {}
        direct_answer = analysis.direct_answer or ""

        # actual_intents: topik asli dari pertanyaan (tidak pernah berisi 'direct_answer')
        # Jika LLM mengisi actual_intents → pakai itu
        # Jika tidak → fallback: pakai intents kalau bukan 'direct_answer', atau no_relevant
        raw_actual = analysis.actual_intents or []
        if raw_actual:
            actual_intents = raw_actual
        elif "direct_answer" not in intents:
            # Bukan direct_answer → actual_intents = intents itu sendiri
            actual_intents = [i for i in intents if i != "direct_answer"]
        else:
            # direct_answer tapi LLM tidak isi actual_intents → fallback no_relevant
            actual_intents = ["no_relevant"]

        # Fallback: Jika LLM tidak mengisi normalized_queries, isi dengan user_text
        # untuk setiap intent yang relevan (kecuali no_relevant dan direct_answer)
        if "direct_answer" not in intents:
            for intent in intents:
                if intent not in ("no_relevant", "direct_answer") and intent not in norm_queries:
                    norm_queries[intent] = user_text

        log_content = (
            f"[AnalyzeQuery] intents={intents} | actual_intents={actual_intents} | "
            f"norm_queries={norm_queries} | "
            f"entities={entities} | "
            f"has_history={has_history} | "
            f"direct_answer={'yes' if direct_answer else 'no'}"
        )

        return {
            "normalized_queries": norm_queries,
            "intents": intents,
            "actual_intents": actual_intents,
            "entities": entities,
            "analysis_reasoning": analysis.reasoning,
            "direct_answer": direct_answer,
            "messages": [
                HumanMessage(content=user_text),
                AIMessage(content=log_content),
            ],
        }


analyzeQueryService = AnalyzeQueryService()

"""
maksud dari analyze_query function ini adalah sebagai wrapper (pembungkus) yang callback node existing.
Karena sebelumnya mungkin node di graph langsung memanggil analyzeQueryService(state) tanpa await, kita buat fungsi async 
ini untuk memastikan kompatibilitas dengan cara pemanggilan yang sudah ada,
sehingga tidak perlu mengubah banyak kode di node atau controller yang sudah menggunakan
analyzeQueryService sebagai callback. Fungsi ini hanya meneruskan state ke service utama dan mengembalikan hasilnya, 
tanpa menambahkan logic tambahan apa pun.
contohnya seperti untuk anak 5 tahun :
1. Kita punya mainan robot yang bisa menjawab pertanyaan.
2. Kita buat sebuah kotak khusus (fungsi analyze_query) yang ketika kita masukkan pertanyaan,
kotak itu akan memberikan pertanyaan itu ke robot (analyzeQueryService) dan mengembalikan jawaban dari robot.
3. Jadi kita bisa terus menggunakan kotak itu untuk bertanya ke robot tanpa harus berbicara l
angsung dengan robot, karena kotak itu sudah tahu cara berbicara dengan robot dan memberikan jawaban kembali kepada kita. 
Kita tinggal masukkan pertanyaan ke kotak, dan kotak yang akan mengurus semuanya untuk kita.
"""
async def analyze_query(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback existing."""
    return await analyzeQueryService(state)
