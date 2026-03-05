"""
Routes v1 — Chatbot API endpoint.

RULE 4: Routes hanya terima & return. Tidak ada logic di sini.
"""

import app.schemas as schemas
from fastapi import APIRouter

from app.controllers.ChatbotController import chatbotController

router = APIRouter()


@router.get("/test")
async def test_endpoint():
    """GET /api/v1/test — Simple test endpoint (no auth required)."""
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
jika ada, akan menampilkan beberapa nilai penting dari state seperti user_text, intents, sources, 
final_answer, jumlah messages, dan jumlah node_results.
"""
@router.post("/chatbot")
async def chatbot_endpoint(input: schemas.ChatbotRequest):
    """POST /api/v1/chatbot — Tanya jawab RAG chatbot."""
    return await chatbotController.call(input.text, input.thread_id)


@router.get("/chatbot/state/{thread_id}")
async def chatbot_state_endpoint(thread_id: str):
    """GET /api/v1/chatbot/state/{thread_id} — Lihat state tersimpan di checkpointer."""
    state = await chatbotController.get_state(thread_id)
    if state and state.values:
        messages = state.values.get("messages", [])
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
                pending_turn = {
                    "turn": len(turns) + 1,
                    "pointer": f"turn_{len(turns) + 1}",
                    "human": content,
                    "using_direct_answer": False,
                }
                continue

            if role in ("ai", "assistant"):
                if content.startswith("[DirectAnswer]"):
                    if pending_turn:
                        pending_turn["using_direct_answer"] = True
                    elif turns:
                        turns[-1]["using_direct_answer"] = True
                    continue

                if content.startswith("["):
                    continue
                if pending_turn:
                    pending_turn["ai"] = content
                    turns.append(pending_turn)
                    pending_turn = None

        return {
            "thread_id": thread_id,
            "has_state": True, #fungsi has_state untuk mengecek apakah state dan values ada atau tidak, jika tidak maka akan return false.
            "values": {
                "user_text": state.values.get("user_text"),
                "intents": state.values.get("actual_intents"),
                "sources": state.values.get("sources"),
                "final_answer": state.values.get("final_answer"),
                # "messages_count": len(messages),
                "turns": turns,
                # "node_results_count": len(state.values.get("node_results", [])),
            },
        }
    return {"thread_id": thread_id, "has_state": False, "values": None}


