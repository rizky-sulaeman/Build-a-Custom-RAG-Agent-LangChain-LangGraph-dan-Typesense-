"""
Generate Answer Service — LLM #2

Satu-satunya tempat LLM dipanggil untuk generate jawaban final.
Tugas: Generated Knowledge Prompting → Final Answer.

RULE: LLM hanya boleh ada di service, TIDAK di tools/controller/routes.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.schemas.ChatbotSchema import RAGState
from core.BaseAgent import BaseAgent
# Model untuk generate answer (bisa di-override via env)
ANA_MODEL_NAME = os.getenv("ANA_MODEL", os.getenv("AGENT_MODEL", "gpt-oss:120b-cloud"))
ana_model = init_chat_model(ANA_MODEL_NAME, temperature=0, model_provider="ollama")


GENERATE_SYSTEM_PROMPT = """\
You are an assistant for question-answering tasks over a local healthcare knowledge base.
Before answering the question, first generate useful background knowledge based on the \
retrieved context. Then use that generated knowledge to produce the final answer.

Instructions:
Step 1 — Knowledge Generation:
Extract or infer key facts, entities, and relationships from the provided context that may \
help answer the question. If the context is empty or insufficient, state that clearly.

Step 2 — Final Answer:
Use the generated knowledge together with the context to answer the user's question.
If the answer cannot be determined from the available data, say that you don't know \
based on the provided information.
Keep the final answer concise (maximum 3 sentences).
Answer in the same language as the user's question.

Output Format:
Generated Knowledge:
<your generated knowledge here>

Final Answer:
<your final answer here>

Retrieved context:
{context}"""


NON_RELEVANT_SYSTEM_PROMPT = """\
You are an assistant for Siloam Hospitals.
The user's query is outside the supported healthcare scope.

Your task:
1. Politely state that you can only help with Siloam healthcare topics.
2. Briefly redirect the user to ask about one of these: Layanan, Dokter/Spesialis, atau Rumah Sakit/Cabang.
3. Keep response concise (max 2 sentences).
"""


class GenerateAnswerService(BaseAgent):
    """Service untuk generate jawaban final berbasis context retrieval."""

    def __init__(self):
        self.model = ana_model
        self.system_prompt = GENERATE_SYSTEM_PROMPT
        self.non_relevant_system_prompt = NON_RELEVANT_SYSTEM_PROMPT
        self.remember_message = (
            "Gunakan thread ID jika Anda ingin mendapat riwayat percakapan. "
            "Jika thread_id tidak diberikan, sistem akan membuat UUID baru sebagai thread ID."
        )

    @staticmethod
    async def format_context(node_results: list) -> str:
        """Format node results menjadi context string untuk prompt."""
        if not node_results:
            return "(Tidak ada context yang tersedia)"

        parts = []
        for nr in node_results:
            node_name = nr.get("node_name", "unknown")
            source = nr.get("source", node_name)
            hits = nr.get("results", [])

            parts.append(f"\n Thread ID: {nr.get('thread_id')}")
            parts.append(f"\n Source: {source} ")
            for i, hit in enumerate(hits, 1):
                content = hit.get("content", "")
                details = hit.get("details", {})

                if content:
                    parts.append(f"[{i}] {content}")
                if details:
                    detail_str = ", ".join(f"{k}: {v}" for k, v in details.items() if v)
                    if detail_str:
                        parts.append(f"    Details: {detail_str}")

        return "\n".join(parts)

    async def __call__(self, state: RAGState) -> dict:
        """Node: Generate final answer — Generated Knowledge Prompting.

        Logic:
        1. Jika intents == ["no_relevant"] → LLM jawab tanpa context
        2. Jika ada node_results → format context + panggil LLM
        """
        node_results = state.get("node_results", [])
        intents = state.get("intents", [])
        normalized_queries = state.get("normalized_queries", {}) or {}
        actual_intents = state.get("actual_intents", []) or []

        # Gunakan query hasil normalisasi untuk generation agar typo user
        # tidak mendominasi jawaban akhir.
        preferred_intents = [
            intent for intent in (actual_intents or intents)
            if intent not in ("direct_answer", "no_relevant")
        ]
        normalized_question_parts = [
            normalized_queries.get(intent)
            for intent in preferred_intents
            if normalized_queries.get(intent)
        ]
        question_for_generation = " | ".join(normalized_question_parts) or state["user_text"]

        if "no_relevant" in intents:
            result = await self.model.ainvoke([
                SystemMessage(content=self.non_relevant_system_prompt),
                HumanMessage(content=state["user_text"]),
            ])
            return {
                "final_answer": result.content,
                "sources": ["General Knowledge"],
                "remember": self.remember_message,
                "messages": [
                    # Jawaban asli — terbaca sebagai history di turn berikutnya
                    AIMessage(content=result.content),
                    # Log internal — difilter oleh _build_conversation_history()
                    AIMessage(content="[GenerateAnswer] non_relevant_handled=true"),
                ],
            }

        if "no_relevant" not in intents and node_results:
            context = await self.format_context(node_results)
        else:
            context = "(Tidak ada context yang tersedia)"

        prompt = self.system_prompt.format(context=context)

        result = await self.model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=question_for_generation),
        ])

        # Extraksi sources dari node_results
        sources = list(set([
            nr.get("source", "")
            for nr in node_results
            if nr.get("source")
        ]))

        return {
            "final_answer": result.content,
            "sources": sources,
            "remember": self.remember_message,
            "messages": [
                # Jawaban asli — terbaca sebagai history di turn berikutnya
                AIMessage(content=result.content),
                # Log internal — difilter oleh _build_conversation_history()
                AIMessage(content=(
                    f"[GenerateAnswer] intents={intents} | context_nodes={len(node_results)} | "
                    f"question={question_for_generation}"
                )),
            ],
        }


generateAnswerService = GenerateAnswerService()


async def generate_answer(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback existing."""
    return await generateAnswerService(state)
