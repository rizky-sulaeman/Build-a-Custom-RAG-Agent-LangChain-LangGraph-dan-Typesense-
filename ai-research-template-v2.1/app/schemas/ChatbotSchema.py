"""
Schema untuk Chatbot RAG API.

Request & Response schema + internal state schema untuk LangGraph.
"""

from pydantic import BaseModel, Field
from typing import Literal, Dict, List, Any, Optional, TypedDict, Annotated
import operator


#  Request / Response Schemas 

"""
semua class dibawah ini adalah logic structured data untuk request dan response API, 
serta state yang dipakai di graph.
Tidak ada logic pemrosesan di sini, hanya definisi struktur data.
"""

class ChatbotRequest(BaseModel):
    """Schema request dari client."""
    text: str = Field(..., min_length=1, max_length=1000, description="Pertanyaan user")
    thread_id: Optional[str | int] = Field(None, description="ID thread chat")


"""
Kenapa normalizer query double di ChatbotResponse dan textAnalysis?
- textAnalysis.normalized_queries: output langsung dari AnalyzeTextService, berisi normalisasi per collection. Ini adalah hasil mentah
 dari LLM yang dipakai untuk retrieval.
- ChatbotResponse.normalized_queries: output yang dikirim ke client. Bisa sama dengan textAnalysis.normalized_queries, atau bisa 
juga sudah diproses 
lebih lanjut (misal: disederhanakan, atau hanya menampilkan yang relevan untuk client).
jadi intinya textAnalysis.normalized_queries adalah hasil langsung dari LLM untuk keperluan internal, 
sedangkan ChatbotResponse.normalized_queries adalah apa yang kita pilih untuk tampilkan ke client. 
Kita bisa memutuskan untuk menampilkan semua normalisasi, atau hanya sebagian, tergantung kebutuhan.
"""

"""
yang jadi pertanyaan siapa yang menentukan direct answer ?:
Yang menentukan direct_answer utamanya adalah model (LLM), bukan hardcoded if-else keyword.

Di analyze_query_service.py, model dipanggil dengan with_structured_output(textAnalysis) dan diminta mengisi 
intents, direct_answer, dll berdasarkan prompt + conversation history.
Prompt-nya secara eksplisit menginstruksikan: kalau jawaban sudah ada di history, set intents=["direct_answer"] dan isi
field direct_answer.
Jadi keputusan deteksi awal = LLM decision.
Tapi ada logic pendukung setelah itu:

Controller di ChatbotController.py mengecek hasil intent; kalau ada direct_answer, alur diarahkan ke node direct_answer_node 
(bypass retrieval RAG).
Ada fallback non-deteksi (mis. actual_intents/normalized_queries) untuk, tapi itu bukan yang memutuskan
direct answer utama.
"""

class ChatbotResponse(BaseModel):

    """Schema response ke client."""
    text: str = Field(description="text asli dari user")
    normalized_queries: Dict[str, Any] = Field(
        default_factory=dict,
        description="normalized text per collection. "
                    "Contoh: {'faq': 'apa itu psikolog anak', 'doctor': 'dokter spesialis psikologi anak'}"
    )
    answer: str = Field(description="Jawaban final dari LLM")
    intents: List[str] = Field(default_factory=list, description="Intent yang terdeteksi")
    sources: List[str] = Field(default_factory=list, description="Collection sumber data yang digunakan")
    remember: str = Field(default="", description="Pesan pengingat penggunaan thread_id untuk riwayat percakapan")
    thread_id: List[Any] = Field(default_factory=list, description="Daftar thread ID dari retrieval yang terpakai")


#  Internal Schemas (LLM Structured Output) 


class textAnalysis(BaseModel):
    """Schema output untuk hasil analisis text dari LLM (Analyze text Service).

    Mendukung multi-intent: satu text bisa punya lebih dari satu intent aktif.
    Mendukung direct_answer: jika jawaban sudah ada di conversation history,
    LLM bisa langsung mengisi jawaban tanpa perlu RAG atau tools.
    """

    intents: List[Literal["faq", "doctor", "hospital", "no_relevant", "direct_answer"]] = Field(
        default_factory=list,
        description="List intent yang terdeteksi. Bisa lebih dari satu. "
                    "Gunakan 'no_relevant' jika text tidak terkait domain healthcare. "
                    "Gunakan 'direct_answer' jika pertanyaan sudah bisa dijawab dari conversation history yang ada."
    )
    normalized_queries: Dict[str, Any] = Field(
        default_factory=dict,
        description="normalized text per collection. "
                    "Contoh: {'faq': 'apa itu psikolog anak', 'doctor': 'dokter spesialis psikologi anak'}"
    )
    entities: Dict[str, str] = Field(
        default_factory=dict,
        description="Named entities extracted. Keys: city, doctor_name, specialization, hospital_name, etc."
    )
    reasoning: str = Field(
        default="",
        description="Penjelasan singkat mengapa intent ini dipilih."
    )
    direct_answer: str = Field(
        default="",
        description="Jawaban langsung dari conversation history jika intent adalah 'direct_answer'. "
                    "Kosongkan jika tidak ada jawaban langsung yang tersedia dari context."
    )
    actual_intents: List[Literal["faq", "doctor", "hospital", "no_relevant"]] = Field(
        default_factory=list,
        description="Intent topik SEBENARNYA dari pertanyaan user, terlepas dari apakah dijawab via direct_answer atau RAG. "
                    "Selalu diisi berdasarkan topik pertanyaan: doctor/hospital/faq/no_relevant. "
                    "Contoh: 'Dokter Rico ada di mana?' → actual_intents: ['doctor']. "
                    "Digunakan agar response API tetap menampilkan intent topik yang relevan."
    )


#  LangGraph State 


class RAGState(TypedDict):
    """State utama untuk simplified RAG graph.

    LLM hanya ada di:
    - analyze_text (service) → intent + normalisasi + direct_answer detection
    - generate_answer (service) → jawaban final

    direct_answer diset oleh analyze_query_service jika pertanyaan user
    sudah bisa dijawab dari conversation history (context sebelumnya),
    sehingga tidak perlu memanggil RAG tools sama sekali.


    """
    user_text: str
    thread_id: Optional[Any]
    normalized_queries: Dict[str, str]
    intents: List[str]          # internal: bisa berisi 'direct_answer'
    actual_intents: List[str]   # topik asli: doctor/hospital/faq/no_relevant
    sources: List[str]          # daftar sumber data yang digunakan
    entities: Dict[str, Any]
    remember: str
    analysis_reasoning: str
    direct_answer: str #jawaban langsung dari conversation history jika intent adalah 'direct_answer'
    node_results: Annotated[List[Dict[str, Any]], operator.add]
    final_answer: str
    messages: Annotated[List[Any], operator.add]
