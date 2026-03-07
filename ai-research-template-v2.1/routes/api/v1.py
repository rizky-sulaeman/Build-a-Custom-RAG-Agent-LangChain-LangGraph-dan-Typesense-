"""
Routes v1 - Chatbot API endpoint.

RULE 4: Routes hanya terima & return. Tidak ada logic di sini.
"""

import app.schemas as schemas
from fastapi import APIRouter

from app.controllers.ChatbotController import chatbotController

router = APIRouter()


@router.get("/test")
async def test_endpoint():
    """GET /api/v1/test - Simple test endpoint (no auth required)."""
    return {"status": "OK", "message": "API is working"}


# @router.post("/test")
# async def endpoint_test(input: schemas.Item):
#     return await sampleController.call(input.text)

"""Endpoint untuk chatbot. Menerima input text dan thread_id, lalu memanggil controller untuk memprosesnya.
- input.text: Pertanyaan atau perintah dari user.
- input.thread_id: ID unik untuk percakapan, digunakan untuk menyimpan state di checkpointer.
Endpoint ini akan mengembalikan hasil dari chatbotController.call, yang merupakan jawaban dari chatbot berdasarkan
input yang diberikan. Endpoint ini juga menggunakan method POST karena menerima data dari client.
Endpoint kedua untuk melihat state yang tersimpan di checkpointer berdasarkan thread_id.
Endpoint ini menggunakan method GET karena hanya mengambil data tanpa mengubah apa pun.
Endpoint ini akan mengembalikan informasi apakah state ada untuk thread_id tersebut, dan
jika ada, akan menampilkan beberapa nilai penting dari state seperti user_text, needs_data, collection, sources,
final_answer, jumlah messages, dan jumlah node_results.
"""
@router.post("/chatbot")
async def chatbot_endpoint(input: schemas.ChatbotRequest):
    """POST /api/v1/chatbot - Tanya jawab RAG chatbot."""
    return await chatbotController.call(input.text, input.thread_id)

"""
 Alur sumber data untuk build_state_response:
 1. Endpoint state menerima thread_id dari URL atau request body.
 2. Endpoint memanggil chatbotController.get_state(thread_id).
 3. Di controller, method itu memanggil self.graph.aget_state(config).
 4. Karena graph di-compile dengan AsyncMongoDBSaver, LangGraph akan
    mengambil checkpoint/state terakhir milik thread_id tersebut.
 5. Checkpointer membaca data itu dari MongoDB collection "checkpoints".
 6. Hasil akhirnya dikembalikan LangGraph sebagai object state snapshot,
    dan isi utama state tersebut ada di state.values.
 7. Struktur state.values mengikuti schema RAGState di
    app/schemas/ChatbotSchema.py.

Jadi fungsi ini tidak query MongoDB secara langsung. Fungsi ini hanya
merapikan data dari state.values agar response API lebih mudah dibaca (logging)
"""
"""
routes/api/v1.py
-> chatbotController.get_state(thread_id)
-> self.graph.aget_state(config)
-> AsyncMongoDBSaver / AsyncRedisMongoDbSaver.py baca checkpoint terakhir dari MongoDB
-> hasilnya balik sebagai state
-> build_state_response() ambil isi dari state.values
"""
def build_state_response(thread_id: str, state):
    """Format state checkpointer menjadi response yang mudah dibaca.

    Data yang dipakai di fungsi ini berasal dari state.values, yaitu payload
    state LangGraph terakhir untuk thread_id tertentu.

    Contoh pengambilan data:
    - state.values.get("messages", []) -> daftar messages terbaru
    - state.values.get("summary", "") -> summary aktif terbaru
    - state.values.get("final_answer") -> jawaban terakhir

    Kenapa pakai .get()?
    Karena isi checkpoint bisa berbeda antar thread atau antar fase, sehingga
    lebih aman memakai default value jika key belum ada.
    """
    if state and state.values:
        # Semua data utama berasal dari snapshot checkpoint yang ada di state.values.
        messages = state.values.get("messages", [])
        accumulated_input_tokens = state.values.get("total_input_tokens", 0)
        accumulated_output_tokens = state.values.get("total_output_tokens", 0)
        last_model_input_tokens = state.values.get("last_model_input_tokens", 0)
        last_model_output_tokens = state.values.get("last_model_output_tokens", 0)
        last_model_mode = state.values.get("last_model_mode", "")
        turns = []
        pending_turn = None

        for msg in messages:
            role = ""
            content = ""

            if isinstance(msg, dict):
                role = (msg.get("type") or msg.get("role") or "").lower()
                content = msg.get("content", "")
            else:
                role = str(getattr(msg, "type", "")).lower()
                content = getattr(msg, "content", "")

            if not role:
                class_name = msg.__class__.__name__.lower()
                if "human" in class_name:
                    role = "human"
                elif "ai" in class_name or "assistant" in class_name:
                    role = "ai"

            if isinstance(content, list):
                content = " ".join(str(item) for item in content)

            if not content:
                continue

            content = str(content)

            if role in ("human", "user"):
                # Simpan pesan user dulu. Nanti akan dipasangkan dengan jawaban AI berikutnya.
                pending_turn = {
                    "turn": len(turns) + 1,
                    "pointer": f"turn_{len(turns) + 1}",
                    "human": content,
                    "needs_data": state.values.get("needs_data", False),
                    "collection": state.values.get("collection"),
                }
                continue

            if role in ("ai", "assistant"):
                # Abaikan message internal/debug agar yang tampil hanya percakapan utama.
                if content.startswith("[InstantResponse]"):
                    continue

                if content.startswith("["):
                    continue
                if pending_turn:
                    # Pasangkan jawaban AI ke pertanyaan user terakhir.
                    pending_turn["ai"] = content
                    turns.append(pending_turn)
                    pending_turn = None

        if turns:
            turns[-1]["input_tokens"] = last_model_input_tokens
            turns[-1]["output_tokens"] = last_model_output_tokens
            turns[-1]["model_mode"] = last_model_mode

        return {
            "thread_id": thread_id,
            "has_state": True,
            "values": {
                "user_text": state.values.get("user_text"),
                "needs_data": state.values.get("needs_data"),
                "collection": state.values.get("collection"),
                "final_answer": state.values.get("final_answer"),
                "latest_model_usage": {
                    "input_tokens": last_model_input_tokens,
                    "output_tokens": last_model_output_tokens,
                    "mode": last_model_mode,
                },
                "turns": turns,
                "summarizer": {
                    "summary": state.values.get("summary", ""),

                    # Counter akumulasi internal tetap disimpan untuk trigger summarizer.
                    "total_input_token": accumulated_input_tokens,
                    "total_output_token": accumulated_output_tokens,
                    "latest_model_mode": last_model_mode,
                    "last_summarized_index": state.values.get("last_summarized_index", 0),
                    "messages_count": len(messages),
                },
            },
        }

    return {"thread_id": thread_id, "has_state": False, "values": None}


@router.post("/chatbot/state")
async def chatbot_state_body_endpoint(input: schemas.ChatbotStateRequest):
    """POST /api/v1/chatbot/state - Lihat state tersimpan di checkpointer via body."""
    thread_id = str(input.thread_id)
    state = await chatbotController.get_state(thread_id)
    return build_state_response(thread_id, state)


@router.get("/chatbot/state/{thread_id}")
async def chatbot_state_endpoint(thread_id: str):
    """GET /api/v1/chatbot/state/{thread_id} - Lihat state tersimpan di checkpointer."""
    state = await chatbotController.get_state(thread_id)
    return build_state_response(thread_id, state)
