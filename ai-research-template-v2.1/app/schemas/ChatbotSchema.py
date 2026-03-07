"""
Schema untuk Chatbot RAG API.

Request & Response schema + internal state schema untuk LangGraph.

SIMPLIFIED INTENT SYSTEM:
- needs_data: bool → satu parameter utama
  * True  → retrieve dari collection → generate answer
  * False → instant response (termasuk no_relevant & jawaban dari history)
- collection: Optional[str] → topik pertanyaan: "doctor" / "hospital" / "faq" / None

STATE MANAGEMENT:
- messages: Annotated[List, manage_messages] → custom reducer (append/replace/combine/remove)
- summary: str → accumulated conversation summary
- summary_history: Annotated[List[str], operator.add] → histori summary lama yang tetap disimpan
- total_input_tokens: int → token tracking untuk summarizer trigger
- total_output_tokens: int → token tracking untuk summarizer trigger
- last_summarized_index: int → index terakhir yang sudah disummarize
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional, TypedDict, Annotated
import operator
from app.utils.message_manager import manage_messages


#  Request / Response Schemas 

class ChatbotRequest(BaseModel):
    """Schema request dari client."""
    text: str = Field(..., min_length=1, max_length=1000, description="Pertanyaan user")
    thread_id: Optional[str | int] = Field(None, description="ID thread chat")


class ChatbotStateRequest(BaseModel):
    """Schema request untuk mengambil state chatbot dari thread_id."""
    thread_id: str | int = Field(..., description="ID thread chat yang ingin dilihat state-nya")


class ChatbotResponse(BaseModel):
    """Schema response ke client.
    
    Simplified: menggunakan needs_data + collection sebagai pengganti intents list.
    """
    text: str = Field(description="text asli dari user")
    normalized_query: str = Field(
        default="",
        description="Normalized query setelah typo fixing dan reformulation"
    )
    answer: str = Field(description="Jawaban final dari LLM")
    needs_data: bool = Field(description="True jika data di-retrieve dari collection, False jika instant response")
    collection: Optional[str] = Field(
        default=None,
        description="Topik pertanyaan: 'doctor', 'hospital', 'faq', atau None jika pertanyaan tidak relevan"
    )
    remember: str = Field(default="", description="Pesan pengingat penggunaan thread_id untuk riwayat percakapan")
    thread_id: List[Any] = Field(default_factory=list, description="Daftar thread ID dari retrieval yang terpakai")


#  Internal Schemas (LLM Structured Output) 


class textAnalysis(BaseModel):
    """Schema output untuk hasil analisis text dari LLM (Analyze text Service).

    Simplified intent: hanya needs_data (bool) + collection (str/None).
    
    Flow:
    - needs_data=True  + collection="doctor"/"hospital"/"faq" → retrieve → generate answer
    - needs_data=False + collection tetap topikal jika relevan → instant response (LLM jawab langsung)
    """

    needs_data: bool = Field(
        description="True jika pertanyaan memerlukan retrieval data dari collection "
                    "(doctor/hospital/faq). False jika bisa dijawab langsung tanpa retrieval "
                    "(termasuk: jawaban sudah ada di conversation history, pertanyaan tidak "
                    "relevan dengan domain healthcare, atau pertanyaan umum)."
    )
    collection: Optional[str] = Field(
        default=None,
        description="Topik pertanyaan atau target retrieval. "
                    "Nilai: 'doctor', 'hospital', atau 'faq' untuk pertanyaan relevan. "
                    "None hanya jika pertanyaan tidak relevan."
    )
    normalized_query: str = Field(
        default="",
        description="Query yang sudah dinormalisasi (typo fixed, slang corrected, reformulated). "
                    "Selalu diisi baik needs_data True maupun False."
    )
    entities: Dict[str, str] = Field(
        default_factory=dict,
        description="Named entities extracted. Keys: city, doctor_name, specialization, hospital_name, etc."
    )
    reasoning: str = Field(
        default="",
        description="Penjelasan singkat mengapa needs_data True/False dipilih."
    )
    instant_response: str = Field(
        default="",
        description="Jawaban langsung jika needs_data=False. "
                    "Diisi jika jawaban sudah ada di conversation history, "
                    "atau jika pertanyaan tidak relevan (polite rejection). "
                    "Kosongkan jika needs_data=True."
    )


#  LangGraph State 


class RAGState(TypedDict):
    """State utama untuk simplified RAG graph.

    Simplified intent system:
    - needs_data: bool → True=retrieve, False=instant response
    - collection: Optional[str] → topik pertanyaan; tetap terisi untuk pertanyaan relevan

    State management:
    - messages: custom reducer (manage_messages) mendukung append/replace/combine/remove
    - summary: ringkasan aktif terbaru yang dipakai untuk context utama
    - summary_history: histori summary lama yang tetap disimpan di state/MongoDB
    - total_input_tokens / total_output_tokens: tracking untuk summarizer trigger
    - last_summarized_index: posisi terakhir messages yang sudah disummarize

    LLM ada di:
    - analyze_query (service)   → needs_data + normalisasi + instant_response
    - generate_answer (service) → node final untuk retrieval mode dan instant mode
    - summarizer (service)      → summarize conversation ketika token threshold terlampaui
    """
    # Core
    user_text: str
    thread_id: Optional[Any]
    needs_data: bool                # True=retrieve from collection, False=instant response
    collection: Optional[str]       # topik pertanyaan: "doctor"/"hospital"/"faq"/None
    normalized_query: str           # single normalized query string
    entities: Dict[str, Any]
    remember: str
    analysis_reasoning: str
    instant_response: str           # jawaban langsung jika needs_data=False

    # Retrieval
    node_results: Annotated[List[Dict[str, Any]], operator.add]
    final_answer: str

    # Messages — custom reducer: mendukung append, replace, combine, remove
    messages: Annotated[List[Any], manage_messages]

    # Summarizer state
    summary: str                    # ringkasan aktif terbaru
    summary_history: Annotated[List[str], operator.add]  # histori summary lama
    total_input_tokens: int         # total input tokens sejak terakhir summarize
    total_output_tokens: int        # total output tokens sejak terakhir summarize
    last_summarized_index: int      # index terakhir di messages yang sudah disummarize
    last_model_input_tokens: int    # input token dari panggilan model terakhir
    last_model_output_tokens: int   # output token dari panggilan model terakhir
    last_model_mode: str            # mode panggilan model terakhir (retrieval/direct/cached)
