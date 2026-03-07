"""
Generate Answer Service — Unified Final Response Node

Node final untuk menghasilkan jawaban akhir pada dua mode:
1. needs_data=True  → generate jawaban berbasis retrieval context
2. needs_data=False → forward instant_response tanpa retrieval tambahan

RULE: LLM hanya boleh ada di service, TIDAK di tools/controller/routes.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.schemas.ChatbotSchema import RAGState
from app.utils.token_tracker import extract_token_usage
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

Conversation summary:
{summary}

Historical summaries:
{summary_history}

Retrieved context:
{context}"""


DIRECT_RESPONSE_SYSTEM_PROMPT = """\
You are a helpful assistant for Siloam Hospitals.

The analyzer has determined that this question does not need new retrieval.
Answer the user directly using the available conversation context below.

Rules:
- If the answer is already present in the summary or recent conversation, answer based on that context.
- If the question is outside Siloam healthcare scope, politely say that you can only help with Siloam hospitals, doctors, services, or healthcare topics.
- Do not invent facts that are not supported by the available context.
- Keep the answer concise and natural.
- Answer in the same language as the user's question.

Conversation summary:
{summary}

Historical summaries:
{summary_history}

Recent conversation:
{history}

Analyzer suggested response:
{suggested_response}
"""


def build_conversation_history(messages: list) -> str:
    """Build readable conversation history without internal log messages."""
    if not messages:
        return ""

    lines = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            content = msg.content or ""
            if content.startswith("["):
                continue
            lines.append(f"AI: {content}")
        elif isinstance(msg, HumanMessage):
            content = msg.content or ""
            lines.append(f"User: {content}")

    return "\n".join(lines) if lines else ""


def build_summary_history_context(summary_history: list, keep_last: int = 3) -> str:
    """Format histori summary lama agar tersedia untuk prompt saat dibutuhkan."""
    if not summary_history:
        return "(Belum ada historical summaries)"

    selected = summary_history[-keep_last:]
    lines = [f"[{idx}] {item}" for idx, item in enumerate(selected, 1) if item]
    return "\n".join(lines) if lines else "(Belum ada historical summaries)"


class GenerateAnswerService(BaseAgent):
    """Service final response untuk retrieval mode dan instant mode."""

    def __init__(self):
        self.model = ana_model
        self.system_prompt = GENERATE_SYSTEM_PROMPT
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
        """Node final untuk membentuk jawaban akhir.

        Jika needs_data=False, node ini mem-forward `instant_response`.
        Jika needs_data=True, node ini memanggil LLM dengan retrieval context.
        """
        needs_data = state.get("needs_data", False)
        node_results = state.get("node_results", [])
        collection = state.get("collection")
        normalized_query = state.get("normalized_query", state["user_text"])
        current_input = state.get("total_input_tokens", 0)
        current_output = state.get("total_output_tokens", 0)
        summary = state.get("summary", "") or "(Belum ada summary)"
        summary_history = build_summary_history_context(state.get("summary_history", []))

        if not needs_data:
            instant_response = state.get("instant_response", "")
            should_call_direct_model = (collection is None) or (not instant_response)

            if should_call_direct_model:
                summary = state.get("summary", "") or "(Belum ada summary)"
                summary_history = build_summary_history_context(state.get("summary_history", []))
                history = build_conversation_history(state.get("messages", [])) or "(Belum ada history terbaru)"
                direct_prompt = DIRECT_RESPONSE_SYSTEM_PROMPT.format(
                    summary=summary,
                    summary_history=summary_history,
                    history=history,
                    suggested_response=instant_response or "(Tidak ada saran jawaban dari analyzer)",
                )
                direct_result = await self.model.ainvoke([
                    SystemMessage(content=direct_prompt),
                    HumanMessage(content=normalized_query),
                ])
                instant_response = direct_result.content
                token_usage = extract_token_usage(direct_result)

                return {
                    "final_answer": instant_response,
                    "remember": self.remember_message,
                    "total_input_tokens": current_input + token_usage.input_tokens,
                    "total_output_tokens": current_output + token_usage.output_tokens,
                    "last_model_input_tokens": token_usage.input_tokens,
                    "last_model_output_tokens": token_usage.output_tokens,
                    "last_model_mode": "instant_response_llm",
                    "messages": [
                        AIMessage(content=instant_response),
                        AIMessage(content=(
                            "[GenerateAnswer] mode=instant_response_llm | "
                            f"collection={collection} | query={normalized_query}"
                        )),
                    ],
                }

            return {
                "final_answer": instant_response,
                "remember": self.remember_message,
                "last_model_input_tokens": 0,
                "last_model_output_tokens": 0,
                "last_model_mode": "instant_response_cached",
                "messages": [
                    AIMessage(content=instant_response),
                    AIMessage(content=(
                        "[GenerateAnswer] mode=instant_response | "
                        f"collection={collection} | query={normalized_query}"
                    )),
                ],
            }

        # Format context dari retrieval results
        if node_results:
            context = await self.format_context(node_results)
        else:
            context = "(Tidak ada context yang tersedia)"

        prompt = self.system_prompt.format(
            context=context,
            summary=summary,
            summary_history=summary_history,
        )

        result = await self.model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=normalized_query),
        ])
        # Track token usage dari LLM call
        token_usage = extract_token_usage(result)

        return {
            "final_answer": result.content,
            "total_input_tokens": current_input + token_usage.input_tokens,
            "total_output_tokens": current_output + token_usage.output_tokens,
            "last_model_input_tokens": token_usage.input_tokens,
            "last_model_output_tokens": token_usage.output_tokens,
            "last_model_mode": "retrieval",
            "remember": self.remember_message,
            "messages": [
                # Jawaban asli — terbaca sebagai history di turn berikutnya
                AIMessage(content=result.content),
                # Log internal — difilter oleh build_conversation_history()
                AIMessage(content=(
                    "[GenerateAnswer] mode=retrieval | "
                    f"collection={collection} | context_nodes={len(node_results)} | "
                    f"query={normalized_query}"
                )),
            ],
        }


generateAnswerService = GenerateAnswerService()


async def generate_answer(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback existing."""
    return await generateAnswerService(state)
