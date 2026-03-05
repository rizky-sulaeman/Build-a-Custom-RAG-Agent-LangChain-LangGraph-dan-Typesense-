
from pydantic import BaseModel, Field  # Untuk validasi dan schema output
from typing import Literal, Dict, List, Any, Optional, TypedDict, Annotated
import operator  # Untuk reducer pada state


#  Pydantic Schemas (untuk structured output dari model) 


class QueryAnalysis(BaseModel):
    """Schema output untuk hasil analisis query user.
    
    Mendukung multi-intent: satu query bisa punya lebih dari satu intent aktif.
    Contoh: "dokter psikolog anak" → intents: ["true", "false"]
    Setiap intent punya normalized_query sendiri yang disesuaikan dengan kebutuhan collection.
    """

    intents: List[Literal["faq", "doctor", "hospital", "no_relevant"]] = Field(
        default_factory=list,
        description="List intent yang terdeteksi. Bisa lebih dari satu. "
                    "Gunakan 'no_relevant' jika query tidak terkait domain healthcare."
    )
    normalized_queries: Dict[str, Any] = Field(
        default_factory=dict,
        description="Mapping intent → normalized query yang sudah di-rewrite khusus untuk collection tersebut. "
                    "MUST be a dict, NOT a list. "
                    "Contoh: {'faq': 'apa itu psikolog anak', 'doctor': 'dokter spesialis psikologi anak'}"
    )
    entities: Dict[str, str] = Field(
        default_factory=dict,
        description="Named entities extracted from the query. Use short snake_case keys "
                    "(e.g. city, doctor_name, specialization, hospital_name, service_type). "
                    "ONLY include keys with actual non-empty values found in the query."
    )
    reasoning: str = Field(
        default="",
        description="Penjelasan singkat mengapa intent ini dipilih dan bagaimana query di-rewrite."
    )


#  Graph State (TypedDict + operator.add untuk append-style) 


class RAGState(TypedDict):
    """State utama untuk simplified RAG graph.
    
    Flow: Analyze Query → Retrieve → Generate Answer
    LLM hanya ada di Analyze Query dan Generate Answer.
    """
    user_query: str                                              # Query mentah dari user
    normalized_queries: Dict[str, str]                           # Mapping intent → normalized query per collection
    intents: List[str]                                           # Intent yang terdeteksi (bisa multi, atau ["no_relevant"])
    entities: Dict[str, Any]                                     # Entities hasil extraction
    analysis_reasoning: str                                      # Reasoning dari analyze_query
    node_results: Annotated[List[Dict[str, Any]], operator.add]  # Hasil dari setiap retrieval node (append-style)
    final_answer: str                                            # Jawaban akhir untuk user
    messages: Annotated[List[Any], operator.add]                 # Message trail untuk debugging