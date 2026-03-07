"""
Chatbot Controller — Compile Graph + Orchestrate

SIMPLIFIED INTENT FLOW + TOKEN-BASED SUMMARIZER:

needs_data=True  → retrieve_node → merge_node → generate_answer ─┐
needs_data=False → generate_answer (instant response mode) ──────┤
                                                                                        ▼
                                                                        check_should_summarize
                                                                            ├─ Yes → summarize_node → END
                                                                            └─ No  → END

RULE 3: Controller bertugas compile graph (lazy load + clean separation).
RULE: Tidak ada LLM di sini. LLM hanya di service.
"""

import json
import uuid
from typing import List

from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END

from app.schemas.ChatbotSchema import RAGState, ChatbotResponse
from app.services.analyze_query_service import analyzeQueryService
from app.services.generate_answer_service import generateAnswerService
from app.services.summarizer_service import summarizerService, check_should_summarize

from app.utils.HttpResponseUtils import response_success, response_error
from core.AsyncRedisMongoDbSaver import AsyncMongoDBSaver
from config.mongoDb import MongoDb
import logging


logger = logging.getLogger(__name__)


#  Controller Class


class ChatbotController:
    """Controller untuk chatbot. Compile graph sekali, pakai ulang.
    
    Flow dengan summarizer:
    Proses penyimpanan percakapan (state) ke MongoDB di aplikasi ini berjalan secara otomatis di belakang layar 
    (under the hood) oleh mekanisme Checkpointer dari LangGraph.Berikut 
    adalah penjelasan detail di file mana dan bagaimana prosesnya:

    """
    """    AsyncRedisMongoDbSaver.py
    Logika penyimpanan aktualnya ada di file: core/AsyncRedisMongoDbSaver.py (Atau file sejenis di folder core/). 
    File ini mengimplementasikan class BaseCheckpointSaver dari LangGraph untuk media MongoDB.

    2. Bagaimana Prosesnya?
    Proses save tidak dilakukan secara manual (seperti Anda memanggil db.collection.insert(...)). 
    Prosesnya dilakukan 100% oleh LangGraph:

  
    Di ChatbotController.call(), aplikasi memanggil graph dengan membawa config:
        config = {
                "configurable": {
                    "thread_id": str(resolved_thread_id),
                    "checkpoint_ns": "",
                }
            }

    User mengirim pesan dengan 
    thread_id (contoh: thread_id="cb21f5af-1554-4381-8960-1dc638dea7ae").'
    
    3. LangGraph pertama-tama akan berbicara dengan AsyncMongoDBSaver untuk mencari state sebelumnya di 
    MongoDB yang cocok dengan thread_id="123".
    Jika ada, LangGraph memuat semua message_manager.py, summarizer_service.py, dan state lama.
    Jika tidak ada, dia mulai dari state awal yang kosong.

    4. LangGraph menjalankan node demi node dimulai dari :
    analyze_query
    routing
    generate_answer


    5. Penyimpanan Otomatis (Auto-Save): Setiap kali sebuah node selesai diproses, LangGraph secara otomatis menjalankan 
    `self.checkpointer.aput()` 
    untuk menyimpan state terbaru ke MongoDB secara persisten.

    Contoh Penerapan: Setelah node `generate_answer` memberikan respon, state percakapan langsung terupdate di database. 
    Jika user kembali di lain waktu menggunakan `thread_id` yang sama,
    LangGraph akan memuat state tersebut sehingga chatbot tetap memiliki konteks pembicaraan sebelumnya (stateful memory).


    6. Serialisasi & Penyimpanan (Serialization):
    AsyncMongoDBSaver mengubah objek `RAGState` menjadi format yang dapat disimpan (JSON/Binary). Data ini kemudian
     disimpan ke MongoDB menggunakan operasi Upsert ke dalam dua koleksi:
    - `checkpoints`: Menyimpan status (state) lengkap terakhir dari percakapan.
    - `checkpoint_writes`: Menyimpan detail perubahan data pada setiap tahapan proses.

    Contoh Penerapan:
    Bayangkan user bertanya "Apa itu AI?". LangGraph memproses dan menyimpan jawabannya. Saat user bertanya 
    "Berikan contohnya", LangGraph menarik data dari MongoDB menggunakan `thread_id` yang sama untuk memahami 
    bahwa "contohnya" merujuk pada "AI", sehingga chatbot tetap nyambung tanpa perlu penjelasan ulang dari user.

    Hubungan dengan Summarizer 
    Ketika Summarizer aktif, ia meringkas riwayat chat yang panjang menjadi satu teks ringkasan (summary) 
    dan menghapus pesan-pesan lama dari state. Karena LangGraph otomatis menyimpan state ke MongoDB 
    di akhir setiap turn, data di database akan diperbarui secara otomatis (otomatis mengecil).

    Contoh Penerapan:
    Jika percakapan sudah mencapai 50 pesan, Summarizer akan merangkumnya menjadi 1 paragraf dan menghapus 
    50 pesan tersebut dari state. LangGraph kemudian mengupdate MongoDB sehingga dokumen untuk thread_id 
    tersebut tidak lagi membengkak. Saat user bertanya lagi, sistem hanya perlu memuat 1 paragraf ringkasan 
    sebagai konteks, bukan 50 pesan.



    """

    def __init__(self):
        # Inisialisasi MongoDB checkpointer untuk state
        self.mongo_db = MongoDb()
        self.checkpointer = AsyncMongoDBSaver(
            # 1. Koneksi ke MongoDB
            mongo_db_instance=self.mongo_db,
            # 2. Nama Collection untuk menyimpan state
            checkpoint_collection_name="checkpoints",
            # 3. Nama Collection untuk menyimpan metadata write
            writes_collection_name="checkpoint_writes",
        )
        # 4. Compile Graph dengan Checkpointer
        self.graph = self.setup(checkpointer=self.checkpointer)

    @staticmethod
    def parse_retrieval(raw_json: str) -> dict:
        """Parse JSON string dari tool retrieval."""
        try:
            return json.loads(raw_json)
        except (json.JSONDecodeError, TypeError):
            return {"source": "unknown", "hits": [], "total_found": 0, "thread_id": None}

    @staticmethod
    def extract_thread_id(parsed: dict, fallback_thread_id=None):
        """Ambil thread_id dari payload retrieval atau fallback ke hit pertama."""
        thread_id = parsed.get("thread_id")
        if thread_id is not None:
            return thread_id

        hits = parsed.get("hits", [])
        if hits:
            return hits[0].get("thread_id")

        return fallback_thread_id

    @staticmethod
    def resolve_thread_id(thread_id):
        """Generate UUID jika thread_id kosong dari client."""
        if thread_id is None:
            return str(uuid.uuid4())
        if isinstance(thread_id, str) and not thread_id.strip():
            return str(uuid.uuid4())
        return thread_id


    #  Retrieval Nodes (No LLM — hanya panggil tools)




    


    #  Routing (No LLM)

    @staticmethod
    def routing_passthrough(state: RAGState) -> dict:
        """Pass-through node — junction untuk fan-out ke retrieval node."""
        return {}


    @staticmethod
    def route_after_analyze(state: RAGState) -> str:
        """
        Conditional edge setelah analyze_query:

        - needs_data=False → generate_answer (jawab langsung via final node)
        - needs_data=True  → routing_node → retrieval → merge → generate_answer
        """
        needs_data = state.get("needs_data", False)

        if not needs_data:
            return "generate_answer"

        return "routing_node"


    @staticmethod
    def route_to_nodes(state: RAGState) -> List[str]:
        """Conditional edge: fan-out ke retrieval node berdasarkan collection."""
        collection = state.get("collection", "faq")
        node_map = {
            "faq": "faq_node",
            "doctor": "doctor_node",
            "hospital": "hospital_node",
        }
        node = node_map.get(collection, "faq_node")
        return [node]


    #  Merge Node (No LLM)

    @staticmethod
    def merge_node(state: RAGState) -> dict:
        """Tag source info pada hits (in-place). Tidak return node_results (append-style)."""
        for nr in state.get("node_results", []):
            node_name = nr.get("node_name", "unknown")
            source = nr.get("source", "")
            for hit in nr.get("results", []):
                hit["source_node"] = node_name
                hit["source_collection"] = source

        total = sum(len(nr.get("results", [])) for nr in state.get("node_results", []))
        return {
            "messages": [AIMessage(content=f"[Merge] total_hits={total}")],
        }


    #  Graph Builder 

    @staticmethod
    def setup(checkpointer=None):
        """Build dan compile LangGraph RAG workflow.
        
        Flow:
        """
        # Lazy import untuk menghindari circular import
        from app.tools.MedicalSearch import (
            faq_node, doctor_node, hospital_node,
        )

        workflow = StateGraph(RAGState)

        # Nodes
        workflow.add_node("analyze_query", analyzeQueryService)
        workflow.add_node("routing_node", ChatbotController.routing_passthrough)
        workflow.add_node("faq_node", faq_node)
        workflow.add_node("doctor_node", doctor_node)
        workflow.add_node("hospital_node", hospital_node)
        workflow.add_node("merge_node", ChatbotController.merge_node)
        workflow.add_node("generate_answer", generateAnswerService)
        workflow.add_node("summarize_node", summarizerService)       # ← NEW

        # Edges
        workflow.add_edge(START, "analyze_query")
        workflow.add_conditional_edges(
            "analyze_query", ChatbotController.route_after_analyze,
            {
                "generate_answer": "generate_answer",
                "routing_node": "routing_node",
            },
        )

        # needs_data=True: RAG retrieval flow
        workflow.add_conditional_edges(
            "routing_node", ChatbotController.route_to_nodes,
            ["faq_node", "doctor_node", "hospital_node"],
        )
        workflow.add_edge("faq_node", "merge_node")
        workflow.add_edge("doctor_node", "merge_node")
        workflow.add_edge("hospital_node", "merge_node")
        workflow.add_edge("merge_node", "generate_answer")

        # generate_answer → check summarizer
        workflow.add_conditional_edges(
            "generate_answer", check_should_summarize,
            {
                "summarize_node": "summarize_node",
                "__end__": END,
            },
        )

        # summarize_node → END
        workflow.add_edge("summarize_node", END)

        return workflow.compile(checkpointer=checkpointer)


    async def call(self, input: str, thread_id=None):
        """Jalankan graph dan return response.

        Checkpointer akan menyimpan state per thread_id.
        Jika thread_id sama dikirim lagi, state sebelumnya akan terbaca.
        """
        try:
            resolved_thread_id = ChatbotController.resolve_thread_id(thread_id)

            config = {
                "configurable": {
                    "thread_id": str(resolved_thread_id),
                    "checkpoint_ns": "",
                }
            }

            logger.info(f"[Checkpointer] Invoking graph with thread_id={resolved_thread_id}")

            result = await self.graph.ainvoke(
                {
                    "user_text": input,
                    "thread_id": resolved_thread_id,
                    "needs_data": False,
                    "collection": None,
                    "normalized_query": "",
                    "instant_response": "",
                },
                config=config,
            )

            logger.info(
                f"[Checkpointer] Graph selesai, needs_data={result.get('needs_data')}, "
                f"collection={result.get('collection')}, "
                f"tokens_in={result.get('total_input_tokens', 0)}, "
                f"tokens_out={result.get('total_output_tokens', 0)}"
            )

            # Extract thread_id dari node_results (jika ada retrieval)
            thread_id_list = [
                nr.get("thread_id")
                for nr in result.get("node_results", [])
                if nr.get("thread_id") is not None
            ]

            if not thread_id_list:
                thread_id_list = [resolved_thread_id]

            # Ambil remember
            remember = result.get("remember", "")
            if not remember:
                remember = next(
                    (
                        nr.get("remember") or nr.get("Remember")
                        for nr in result.get("node_results", [])
                        if (nr.get("remember") or nr.get("Remember"))
                    ),
                    "",
                )

            data = ChatbotResponse(
                text=input,
                normalized_query=result.get("normalized_query", ""),
                answer=result.get("final_answer", ""),
                needs_data=result.get("needs_data", False),
                collection=result.get("collection"),
                remember=remember,
                thread_id=thread_id_list,
            )
            return response_success(data.model_dump())

        except Exception as e:
            logger.error(f"Chatbot error: {e}", exc_info=True)
            return response_error(e)

    async def get_state(self, thread_id: str):
        """Ambil state tersimpan dari checkpointer by thread_id."""
        config = {
            "configurable": {
                "thread_id": str(thread_id),
                "checkpoint_ns": "",
            }
        }
        state = await self.graph.aget_state(config)
        return state


# Singleton instance
chatbotController = ChatbotController()
