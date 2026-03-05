"""
Direct Answer Service — Bypass RAG

Service ini TIDAK memanggil LLM.
Tugasnya hanya mengambil `direct_answer` yang sudah diisi oleh
AnalyzeQueryService (dari conversation history / context sebelumnya)
dan meng-set-nya sebagai `final_answer`.

Dengan kata lain: jika LLM di analyze_query sudah tahu jawabannya
dari context, node ini cukup "forward" jawaban itu ke output
tanpa perlu RAG, tanpa perlu tools, tanpa LLM.

RULE: Tidak ada LLM di sini. LLM hanya di service, dan sudah
      dipanggil oleh AnalyzeQueryService sebelumnya dalam artian ini adalah file agar tidak terlalu numpuk di analyze_query_service.py.
"""

from langchain_core.messages import AIMessage
from app.schemas.ChatbotSchema import RAGState


class DirectAnswerService:
    """
    Node service untuk memproses direct_answer dari conversation context.

    Tidak ada LLM call di sini. Jawaban sudah disiapkan oleh
    AnalyzeQueryService saat mendeteksi intent 'direct_answer'.

    Flow:
    AnalyzeQueryService → (direct_answer terisi) → DirectAnswerService → END
                                                    (set final_answer)
    """

    async def __call__(self, state: RAGState) -> dict:
        """
        Node: Forward direct_answer sebagai final_answer.

        Ambil `direct_answer` dari state (sudah diisi oleh analyze_query),
        lalu set sebagai `final_answer`. Tidak ada operasi lain.
        """
        direct_answer = state.get("direct_answer", "")

        # Fallback jika entah bagaimana direct_answer kosong
        # (seharusnya tidak terjadi jika routing benar)
        if not direct_answer:
            direct_answer = "Maaf, saya tidak dapat menemukan jawaban dari percakapan sebelumnya."

        # actual_intents ke nama koleksi untuk 'sources'
        actual_intents = state.get("actual_intents", [])
        intent_to_source = {
            "doctor": "Doctor Collection",
            "hospital": "Hospital Collection",
            "faq": "FAQ Collection",
            "no_relevant": "General Knowledge"
        }
        sources = list(set([
            intent_to_source.get(intent, "Conversation Context") 
            for intent in actual_intents
        ]))

        return {
            "final_answer": direct_answer,
            "sources": sources,
            "messages": [
                # Jawaban asli terbaca sebagai history di turn berikutnya
                AIMessage(content=direct_answer),
                # Log internal difilter oleh _build_conversation_history()
                AIMessage(content=(
                    f"[DirectAnswer] answered_from_context=true | "
                    f"answer_length={len(direct_answer)}"
                )),
            ],
        }


directAnswerService = DirectAnswerService()


async def direct_answer(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback."""
    return await directAnswerService(state)
