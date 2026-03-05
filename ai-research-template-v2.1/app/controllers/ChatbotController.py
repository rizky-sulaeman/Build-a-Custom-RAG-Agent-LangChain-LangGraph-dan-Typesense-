"""
Chatbot Controller — Compile Graph + Orchestrate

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
from app.services.direct_answer_service import directAnswerService
from app.tools.MedicalSearch import doctorTools, faqTools, hospitalTools
from app.utils.HttpResponseUtils import response_success, response_error
from core.AsyncRedisMongoDbSaver import AsyncMongoDBSaver
from config.mongoDb import MongoDb
import logging

logger = logging.getLogger(__name__)


#  Retrieval Nodes (No LLM — hanya panggil tools)
"""
static method adalah metode yang terkait dengan kelas tetapi tidak bergantung pada instance kelas tersebut.
Static method didekorasi dengan @staticmethod dan tidak menerima parameter self atau cls.
Static method digunakan untuk fungsi yang secara logis terkait dengan kelas tetapi tidak memerlukan akses ke data instance atau kelas.
Dalam konteks ChatbotController, static method digunakan untuk mendefinisikan node-node dalam graph yang bertugas melakukan retrieval data dari berbagai sumber (FAQ, Doctor, Hospital)
 tanpa perlu mengakses atau memodifikasi state internal kelas.
Dengan menggunakan static method, kita bisa memanggil metode-metode ini tanpa harus membuat instance dari ChatbotController, yang sesuai dengan peran mereka sebagai fungsi utilitas dalam graph.
"""



#  Controller Class


class ChatbotController:
    """Controller untuk chatbot. Compile graph sekali, pakai ulang."""
    """
    fungsi dari checkpointer di sini adalah untuk menyimpan state graph per thread_id, sehingga jika ada input dengan 
    thread_id yang sama, state sebelumnya bisa terbaca dan diproses ulang oleh graph.
    Checkpointer ini menggunakan MongoDB sebagai backend penyimpanan, dengan dua koleksi utama:
    1. checkpoints: untuk menyimpan state graph saat ini per thread_id.
    2. checkpoint_writes: untuk menyimpan log perubahan state (history) per thread_id, yang bisa digunakan untuk 
    Dengan adanya checkpointer ini, chatbot bisa "mengingat" percakapan sebelumnya dalam thread yang sama, sehingga
      memungkinkan untuk memberikan jawaban yang lebih kontekstual dan relevan berdasarkan history percakapan.
    apa saja paramter yang disimpan di state graph?:
    State graph menyimpan berbagai parameter yang diperlukan untuk memproses input user dan menghasilkan jawaban yang relevan.
      Beberapa parameter utama yang disimpan di state graph antara lain:
    - user_text: teks asli yang dimasukkan oleh user.
    - normalized_queries: hasil normalisasi query untuk setiap intent yang relevan (misalnya, query yang sudah disesuaikan 
    untuk pencarian di FAQ, Doctor, Hospital).
    - thread_id: ID untuk mengidentifikasi percakapan (thread) tertentu.
    - intents: daftar intent yang terdeteksi dari input user (bisa berisi 'direct_answer' jika jawabannya sudah ada di context).
    - actual_intents: daftar intent topik asli (doctor/hospital/faq/no_relevant) yang digunakan untuk response API.
    - sources: daftar sumber data yang digunakan untuk menjawab pertanyaan (misalnya, "Doctor Collection", "FAQ Collection").
    - entities: named entities yang diekstrak dari input user (misalnya, city, doctor_name, specialization).
    - analysis_reasoning: penjelasan singkat tentang alasan pemilihan intent tertentu.
    - direct_answer: jawaban langsung yang diambil dari conversation history jika intent adalah 'direct_answer'.
    - node_results: hasil retrieval dari berbagai nodes (FAQ, Doctor, Hospital) yang akan digunakan untuk generate final answer.
    - final_answer: jawaban akhir yang akan diberikan ke user setelah diproses oleh generate
        answer service.
    - messages: log internal berupa list pesan yang bisa digunakan untuk debugging atau analisis lebih lanjut.
    bagaimana flow routing setelah analyze_query_service?:
    Setelah analyze_query_service memproses input user, routing akan menentukan jalur selanjutnya berdasarkan intent yang terdeteksi:
    1. Jika intent "direct_answer" terdeteksi, routing akan langsung mengarahkan ke direct_answer_node, yang akan 
    mengambil jawaban langsung dari conversation history dan mengembalikannya ke user tanpa melalui proses RAG.
    2. Jika intent hanya "no_relevant", routing akan langsung mengarahkan ke generate_answer, yang akan memberikan jawaban 
    tanpa context karena pertanyaan dianggap tidak relevan dengan domain healthcare.
    3. Untuk intent lainnya (misalnya, doctor, hospital, faq), routing akan mengarahkan ke routing_node, yang kemudian akan
      ke nodes retrieval yang sesuai (faq_node, doctor_node, hospital_node) berdasarkan intent yang terdeteksi. 
      Hasil dari nodes retrieval ini akan digabungkan di merge_node sebelum akhirnya diproses oleh generate_answer untuk 
      menghasilkan jawaban akhir.
    """

    def __init__(self):
        # Inisialisasi MongoDB checkpointer untuk state
        self.mongo_db = MongoDb()
        self.checkpointer = AsyncMongoDBSaver(
            mongo_db_instance=self.mongo_db,
            checkpoint_collection_name="checkpoints", #koleksi untuk menyimpan state graph per thread_id 
            writes_collection_name="checkpoint_writes", #koleksi untuk menyimpan log perubahan state (history) per thread_id
        )
        self.graph = self.setup(checkpointer=self.checkpointer)

    @staticmethod
    def parse_retrieval(raw_json: str) -> dict:
        """Parse JSON string dari tool retrieval."""
        try:
            return json.loads(raw_json)
        except (json.JSONDecodeError, TypeError):
            return {"source": "unknown", "hits": [], "total_found": 0, "thread_id": None}
    """fungsi extract_thread_id digunakan untuk mengambil thread_id dari hasil parsing JSON retrieval.
    Fungsi ini mencoba mengambil thread_id langsung dari parsed dict. Jika tidak ditemukan, ia akan mencoba mengambil thread_id dari
    hits pertama (jika ada). Jika masih tidak ditemukan, ia akan menggunakan fallback_thread_id yang diberikan sebagai argumen.
    Fungsi resolve_thread_id digunakan untuk memastikan bahwa setiap thread_id yang digunakan dalam graph memiliki nilai yang valid.
    Jika thread_id yang diberikan kosong atau hanya berisi spasi, fungsi ini akan menghasilkan UUID baru sebagai thread_id. 
    Dengan kedua fungsi ini, kita bisa memastikan bahwa setiap percakapan (thread) memiliki thread_id yang konsisten, 
    baik yang berasal dari hasil retrieval maupun yang dihasilkan secara otomatis jika tidak ada thread_id yang diberikan.
    """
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
    """fungsi resolve_thread_id digunakan untuk memastikan bahwa setiap thread_id yang digunakan dalam graph
      memiliki nilai yang valid.
Jika thread_id yang diberikan kosong atau hanya berisi spasi, fungsi ini akan menghasilkan UUID baru"""
    @staticmethod
    def resolve_thread_id(thread_id):
        """Generate UUID jika thread_id kosong dari client."""
        if thread_id is None:
            return str(uuid.uuid4())
        if isinstance(thread_id, str) and not thread_id.strip():
            return str(uuid.uuid4())
        return thread_id


    @staticmethod
    def faq_node(state: RAGState) -> dict:
        """Retrieve 10 data dari FAQ collection."""
        query = state.get("normalized_queries", {}).get("faq", state["user_text"])
        parsed = ChatbotController.parse_retrieval(faqTools.retrieve_faq(query))
        thread_id = ChatbotController.extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember":"Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "faq",
                "source": "FAQ Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
            }],
            "messages": [AIMessage(content=f"[FAQ] hits={len(parsed.get('hits', []))}")],
        }


    @staticmethod
    def doctor_node(state: RAGState) -> dict:
        """Retrieve 10 data dari Doctor collection."""
        query = state.get("normalized_queries", {}).get("doctor", state["user_text"])
        parsed = ChatbotController.parse_retrieval(doctorTools.retrieve_doctor(query))
        thread_id = ChatbotController.extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember":"Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "doctor",
                "source": "Doctor Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
        }],
        "messages": [AIMessage(content=f"[Doctor] hits={len(parsed.get('hits', []))}")],
    }


    @staticmethod
    def hospital_node(state: RAGState) -> dict:
        """Retrieve 10 data dari Hospital collection."""
        query = state.get("normalized_queries", {}).get("hospital", state["user_text"])
        parsed = ChatbotController.parse_retrieval(hospitalTools.retrieve_hospital(query))
        thread_id = ChatbotController.extract_thread_id(parsed, state.get("thread_id"))
        return {
            "node_results": [{
                "Remember":"Gunakan thread ID Jika Anda Ingin Mendapat Sebuah Riwayat Percakapan, Jika Tidak Ada Thread ID yang Diberikan, Sistem Akan Membuat UUID Baru Sebagai Thread ID.",
                "node_name": "hospital",
                "source": "Hospital Collection",
                "results": parsed.get("hits", []),
                "normalized_query": query,
                "thread_id": thread_id,
            }],
            "messages": [AIMessage(content=f"[Hospital] hits={len(parsed.get('hits', []))}")],
        }


#  Routing (No LLM)


    @staticmethod
    def routing_passthrough(state: RAGState) -> dict:
        """Pass-through node — junction untuk fan-out ke retrieval nodes."""
        return {}


    @staticmethod
    def route_after_analyze(state: RAGState) -> str:
        """
        Conditional edge setelah analyze_query:

        - "direct_answer"  → direct_answer_node  (jawab dari context, bypass RAG)
        - "no_relevant"    → generate_answer      (tolak dengan sopan)
        - lainnya          → routing_node          → retrieval nodes → merge → generate_answer
        """
        intents = state.get("intents", [])

        # PRIORITAS 1: Ada jawaban langsung dari context history
        if "direct_answer" in intents:
            return "direct_answer_node"

        # PRIORITAS 2: Query tidak relevan dengan domain healthcare
        if intents == ["no_relevant"]:
            return "generate_answer"

        # DEFAULT: Lanjut ke RAG retrieval
        return "routing_node"


    @staticmethod
    def route_to_nodes(state: RAGState) -> List[str]:
        """Conditional edge: fan-out ke retrieval nodes berdasarkan intents."""
        intents = state.get("intents", [])
        node_map = {"faq": "faq_node", "doctor": "doctor_node", "hospital": "hospital_node"}
        nodes = [node_map[i] for i in intents if i in node_map]
        return nodes if nodes else ["faq_node"]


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
        """
        workflow = StateGraph(RAGState)

        # Nodes
        workflow.add_node("analyze_query", analyzeQueryService)
        workflow.add_node("direct_answer_node", directAnswerService)   # ← NEW: bypass RAG
        workflow.add_node("routing_node", ChatbotController.routing_passthrough)
        workflow.add_node("faq_node", ChatbotController.faq_node)
        workflow.add_node("doctor_node", ChatbotController.doctor_node)
        workflow.add_node("hospital_node", ChatbotController.hospital_node)
        workflow.add_node("merge_node", ChatbotController.merge_node)
        workflow.add_node("generate_answer", generateAnswerService)

        # Edges
        workflow.add_edge(START, "analyze_query")
        workflow.add_conditional_edges(
            "analyze_query", ChatbotController.route_after_analyze,
            {
                "direct_answer_node": "direct_answer_node",  # ← NEW route
                "routing_node": "routing_node",
                "generate_answer": "generate_answer",
            },
        )

        # direct_answer: langsung ke END (no RAG, no tools)
        workflow.add_edge("direct_answer_node", END)          # ← NEW edge

        # RAG retrieval flow
        workflow.add_conditional_edges(
            "routing_node", ChatbotController.route_to_nodes,
            ["faq_node", "doctor_node", "hospital_node"],
        )
        workflow.add_edge("faq_node", "merge_node")
        workflow.add_edge("doctor_node", "merge_node")
        workflow.add_edge("hospital_node", "merge_node")
        workflow.add_edge("merge_node", "generate_answer")
        workflow.add_edge("generate_answer", END)

        return workflow.compile(checkpointer=checkpointer)


    async def call(self, input: str, thread_id=None):
        """Jalankan graph dan return response.

        Checkpointer akan menyimpan state per thread_id.
        Jika thread_id sama dikirim lagi, state sebelumnya akan terbaca.
        """
        try:
            resolved_thread_id = ChatbotController.resolve_thread_id(thread_id)

            # Config untuk LangGraph checkpointer
            # checkpoint_ns WAJIB ada agar aput_writes tidak KeyError
            config = {
                "configurable": {
                    "thread_id": str(resolved_thread_id),
                    "checkpoint_ns": "",   # required by AsyncMongoDBSaver.aput_writes
                }
            }

            logger.info(f"[Checkpointer] Invoking graph with thread_id={resolved_thread_id}")

            result = await self.graph.ainvoke(
                {
                    "user_text": input,
                    "normalized_queries": {},  # inisialisasi agar analyze_query_service tidak error saat akses normalized_queries
                    "thread_id": resolved_thread_id,
                    "direct_answer": "",     # inisialisasi agar RAGState valid dari awal
                    "actual_intents": [],     # inisialisasi agar RAGState valid dari awal
                    "sources": [],            # inisialisasi agar RAGState valid dari awal
                },
                config=config,
            )

            logger.info(f"[Checkpointer] Graph selesai, intents={result.get('intents')}")

            thread_id = [
                nr.get("thread_id")
                for nr in result.get("node_results", [])
                if nr.get("thread_id") is not None
            ]

            if not thread_id:
                thread_id = [resolved_thread_id]

            intents = result.get("intents", [])          # internal (bisa berisi 'direct_answer')
            actual_intents = result.get("actual_intents", [])  # topik asli untuk response API

            # Gunakan actual_intents untuk response — selalu doctor/hospital/faq/no_relevant
            # Jika actual_intents kosong (fallback), pakai intents tanpa 'direct_answer'
            display_intents = actual_intents or [
                i for i in intents if i != "direct_answer"
            ] or intents

            # Ambil sources yang sudah di-set oleh node (direct_answer_service / generate_answer_service)
            sources = result.get("sources", [])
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
                normalized_queries=result.get("normalized_queries", {}),
                answer=result.get("final_answer", ""),
                intents=display_intents,   # actual intent yang tampil ke user
                sources=sources,           # sumber asli (misal: Doctor Collection)
                remember=remember,
                thread_id=thread_id,
            )
            return response_success(data.model_dump())

        except Exception as e:
            logger.error(f"Chatbot error: {e}", exc_info=True)
            return response_error(e)

    async def get_state(self, thread_id: str):
        """Ambil state tersimpan dari checkpointer by thread_id.

        Berguna untuk debugging dan verifikasi checkpointer berfungsi.
        """
        config = {
            "configurable": {
                "thread_id": str(thread_id),
                "checkpoint_ns": "",   # konsisten dengan saat ainvoke
            }
        }
        state = await self.graph.aget_state(config)
        return state


# Singleton instance
chatbotController = ChatbotController()
