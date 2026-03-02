
from pydantic import BaseModel, Field  # Untuk validasi dan schema output
from typing import Literal, Dict, List, Any, Optional, TypedDict, Annotated
import operator  # Untuk reducer pada state


# ── Pydantic Schemas (untuk structured output dari model) ──────────────


class QueryAnalysis(BaseModel):
    """Schema output untuk hasil analisis query user.
    
    Mendukung multi-intent: satu query bisa punya lebih dari satu intent aktif.
    Contoh: "dokter psikolog anak" → intents: ["faq", "doctor"]
    Setiap intent punya normalized_query sendiri yang disesuaikan dengan kebutuhan collection.
    """
    is_relevant: bool = Field(
        description="True jika query relevan dengan domain healthcare (FAQ/Doctor/Hospital). "
                    "False jika query di luar domain (misal: cuaca, politik, resep masakan)."
    )
    intents: List[Literal["faq", "doctor", "hospital"]] = Field(
        default_factory=list,
        description="List intent yang terdeteksi. Bisa lebih dari satu. "
                    "Kosong jika is_relevant=False."
    )
    normalized_queries: Dict[str, Any] = Field(
        default_factory=dict,
        description="Mapping intent → normalized query yang sudah di-rewrite khusus untuk collection tersebut. "
                    "MUST be a dict, NOT a list. "
                    "Contoh: {'faq': 'apa itu psikolog anak', 'doctor': 'dokter spesialis psikologi anak'}"
    )
    entities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Entities yang terdeteksi dari query. Values bisa string atau null. "
                    "Contoh: {'city': 'Jakarta', 'specialization': 'jantung', 'hospital_name': null}"
    )
    reasoning: str = Field(
        default="",
        description="Penjelasan singkat mengapa intent ini dipilih dan bagaimana query di-rewrite."
    )
    needs_orchestrator: bool = Field(
        default=True,
        description="True jika perlu dikirim ke orchestrator (query relevan). "
                    "False jika bisa dijawab langsung tanpa retrieval."
    )
    direct_answer: Optional[str] = Field(
        default=None,
        description="Jawaban langsung jika needs_orchestrator=False dan query tidak relevan domain. "
                    "None jika perlu orchestrator."
    )


class RoutingDecision(BaseModel):
    """Schema output untuk keputusan routing orchestrator."""
    target_agents: List[Literal["faq", "doctor", "hospital"]] = Field(
        description="List agent yang harus dipanggil berdasarkan query."
    )
    reasoning: str = Field(description="Alasan routing ke agent tertentu.")


class AgentResult(BaseModel):
    """Schema untuk hasil retrieval dari masing-masing agent.
    
    Setiap agent menghasilkan AgentResult yang berisi:
    - agent_name: identitas agent (faq/doctor/hospital)
    - source: nama collection Typesense yang digunakan
    - results: list dokumen yang di-retrieve, sudah di-simplify
    - confidence: skor kepercayaan rata-rata hasil retrieval
    - normalized_query: query yang digunakan oleh agent ini (bisa berbeda antar agent)
    """
    agent_name: str = Field(description="Nama agent yang menghasilkan jawaban.")
    source: str = Field(description="Collection sumber data.")
    results: List[Dict[str, Any]] = Field(default_factory=list, description="List hasil retrieval.")
    confidence: float = Field(default=0.0, description="Confidence score rata-rata.")
    normalized_query: str = Field(default="", description="Query yang dipakai agent ini untuk retrieval.")


# ── Graph State (TypedDict + operator.add untuk append-style) ──────────


class RAGState(TypedDict):
    """State utama untuk multi-agent RAG graph.
    
    Field dengan `Annotated[..., operator.add]` mendukung append-style update
    sehingga hasil dari parallel agent nodes bisa di-merge otomatis oleh LangGraph.
    """
    user_query: str                                              # Query mentah dari user
    normalized_queries: Dict[str, str]                           # Mapping intent → normalized query per agent
    intents: List[str]                                           # Intent yang terdeteksi (bisa multi)
    entities: Dict[str, Any]                                     # Entities hasil extraction
    analysis_reasoning: str                                      # Reasoning dari analyze_query
    is_relevant: bool                                            # Apakah query relevan dengan domain
    needs_orchestrator: bool                                     # Apakah perlu orchestrator
    direct_answer: str                                           # Jawaban langsung jika tidak perlu orchestrator
    routing_targets: List[str]                                   # Agent mana saja yang dipanggil
    routing_reasoning: str                                       # Reasoning dari orchestrator
    agent_results: Annotated[List[Dict[str, Any]], operator.add] # Hasil dari setiap agent (append-style)
    aggregated_results: List[Dict[str, Any]]                     # Hasil setelah merge & rerank
    final_answer: str                                            # Jawaban akhir untuk user
    messages: Annotated[List[Any], operator.add]                 # Message trail untuk debugging