"""
Instant Response Service — Bypass RAG (needs_data=False)

Service ini TIDAK memanggil LLM.
Tugasnya hanya mengambil `instant_response` yang sudah diisi oleh
AnalyzeQueryService dan meng-set-nya sebagai `final_answer`.

Menangani semua kasus needs_data=False:
- Jawaban dari conversation history
- Pertanyaan tidak relevan (polite rejection)

RULE: Tidak ada LLM di sini. LLM hanya di service AnalyzeQuery & GenerateAnswer.
"""

from langchain_core.messages import AIMessage
from app.schemas.ChatbotSchema import RAGState


class InstantResponseService:
    """
    Node service untuk memproses instant_response (needs_data=False).

    Tidak ada LLM call di sini. Jawaban sudah disiapkan oleh
    AnalyzeQueryService saat mendeteksi needs_data=False.

    Flow:
    AnalyzeQueryService → (needs_data=False) → InstantResponseService → END
                                                (set final_answer)
    """

    async def __call__(self, state: RAGState) -> dict:
        """
        Node: Forward instant_response sebagai final_answer.

        Ambil `instant_response` dari state (sudah diisi oleh analyze_query),
        lalu set sebagai `final_answer`. Tidak ada operasi lain.
        """
        instant_response = state.get("instant_response")


        return {
            "final_answer": instant_response,
            "messages": [
                # Jawaban asli terbaca sebagai history di turn berikutnya
                AIMessage(content=instant_response),
                # Log internal difilter oleh build_conversation_history()
                AIMessage(content=(
                    f"[InstantResponse] needs_data=false | "
                    f"answer_length={len(instant_response)}"
                )),
            ],
        }


instantResponseService = InstantResponseService()


async def instant_response(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback."""
    return await instantResponseService(state)
