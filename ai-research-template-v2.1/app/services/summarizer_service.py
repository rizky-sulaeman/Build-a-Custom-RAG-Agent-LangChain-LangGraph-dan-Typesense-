"""
Summarizer Service — Token-Based Conversation Summarizer

Service ini dipanggil secara conditional setelah jawaban dihasilkan.
Trigger: total_input_tokens > THRESHOLD atau total_output_tokens > THRESHOLD.

Flow:
1. check_should_summarize() → conditional edge (summarize / END)
2. SummarizerService.__call__() → LLM summarize → update state
   - Combine old messages menjadi summary
   - Remove old messages dari state
   - Reset token counters
   - Update last_summarized_index

RULE: LLM hanya boleh ada di service.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.schemas.ChatbotSchema import RAGState
from app.utils.message_manager import MessageOp
from app.utils.token_tracker import extract_token_usage
from core.BaseAgent import BaseAgent
import logging

logger = logging.getLogger(__name__)

#Threshold untuk memicu summarization, bisa di-override via environment variables

# Token thresholds — bisa di-override via environment variables
INPUT_TOKEN_THRESHOLD = int(os.getenv("SUMMARIZER_INPUT_THRESHOLD", "3000"))
OUTPUT_TOKEN_THRESHOLD = int(os.getenv("SUMMARIZER_OUTPUT_THRESHOLD", "3000"))

# Model untuk summarizer (bisa berbeda dari model utama, biasanya lebih kecil/cepat)
SUMMARIZER_MODEL_NAME = os.getenv("SUMMARIZER_MODEL", os.getenv("AGENT_MODEL", "gpt-oss:120b-cloud"))
summarizer_model = init_chat_model(SUMMARIZER_MODEL_NAME, temperature=0, model_provider="ollama")


SUMMARIZER_SYSTEM_PROMPT = """\
You are a conversation summarizer for a healthcare chatbot (Siloam Hospitals).

Your task is to create a concise but complete summary of the conversation below.
The summary must preserve:
1. All key facts mentioned (doctor names, hospital names, specializations, locations)
2. Questions asked and answers given
3. Any important context needed for future follow-up questions

If there is an existing summary from earlier in the conversation, incorporate it
into the new summary seamlessly.

Format:
- Write in the same language as the conversation (usually Indonesian/English mix)
- Be concise but complete — no critical information should be lost
- Maximum 500 words

Existing summary (if any):
{existing_summary}

Conversation to summarize:
{conversation}
"""


def check_should_summarize(state: RAGState) -> str:
    """Conditional edge: cek apakah summarization diperlukan.

    Trigger ketika:
    - total_input_tokens > INPUT_TOKEN_THRESHOLD (default 3000)
    ATAU
    - total_output_tokens > OUTPUT_TOKEN_THRESHOLD (default 3000)

    Returns:
        "summarize_node" jika perlu summarize, "__end__" jika tidak
    """
    total_input = state.get("total_input_tokens", 0)
    total_output = state.get("total_output_tokens", 0)

    should_summarize = (
        total_input > INPUT_TOKEN_THRESHOLD
        or total_output > OUTPUT_TOKEN_THRESHOLD
    )

    if should_summarize:
        logger.info(
            f"[Summarizer] Trigger! input_tokens={total_input} (threshold={INPUT_TOKEN_THRESHOLD}) | "
            f"output_tokens={total_output} (threshold={OUTPUT_TOKEN_THRESHOLD})"
        )
        return "summarize_node"

    logger.debug(
        f"[Summarizer] No trigger. input_tokens={total_input} | output_tokens={total_output}"
    )
    return "__end__"


class SummarizerService(BaseAgent):
    """Service untuk meringkas conversation history berdasarkan token threshold.

    Flow:
    1. Ambil messages dari last_summarized_index sampai latest
    2. Combine messages tersebut menjadi text
    3. Kirim ke summarizer LLM bersama existing summary
    4. Simpan summary lama ke history lalu update summary aktif di state
    5. Remove old messages yang sudah diringkas (via MessageOp)
    6. Reset token counters
    """

    def __init__(self):
        self.model = summarizer_model
        self.system_prompt = SUMMARIZER_SYSTEM_PROMPT

    async def __call__(self, state: RAGState) -> dict:
        """Node: Summarize conversation history.

        Mengambil messages yang belum di-summarize (dari last_summarized_index),
        menggabungkannya, dan mengirim ke LLM untuk diringkas.
        Kemudian menghapus messages lama dan menggantinya dengan summary.
        """
        messages = state.get("messages", [])
        last_idx = state.get("last_summarized_index", 0)
        existing_summary = state.get("summary", "")
        summary_history = state.get("summary_history", [])

        # Ambil messages yang perlu di-summarize.
        # Penting: jangan memotong satu turn di tengah. Kita simpan seluruh
        # turn terbaru (mulai dari HumanMessage terakhir sampai akhir) agar
        # summary tidak berisi pertanyaan yang terlihat "belum dijawab".
        preserve_from = self._find_latest_turn_start(messages)
        if preserve_from <= 0:
            # Tidak cukup messages untuk di-summarize atau belum ada turn utuh.
            logger.info("[Summarizer] Not enough messages to summarize, skipping.")
            return {}

        # Messages yang akan di-summarize: dari last_idx sampai sebelum turn terakhir.
        summarize_end = preserve_from
        if summarize_end <= last_idx:
            logger.info("[Summarizer] No new messages to summarize since last index.")
            return {}

        messages_to_summarize = messages[last_idx:summarize_end]

        # Format messages menjadi text untuk prompt
        conversation_text = self._format_messages_for_summary(messages_to_summarize)

        if not conversation_text.strip():
            logger.info("[Summarizer] No meaningful content to summarize.")
            return {}

        # Generate summary via LLM
        prompt = self.system_prompt.format(
            existing_summary=existing_summary or "(Belum ada summary sebelumnya)",
            conversation=conversation_text,
        )

        result = await self.model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content="Please summarize the conversation above."),
        ])

        new_summary = result.content

        # Track token dari summarizer LLM call itu sendiri
        token_usage = extract_token_usage(result)

        # Buat MessageOp untuk remove messages lama yang sudah di-summarize
        indices_to_remove = list(range(last_idx, summarize_end))

        logger.info(
            f"[Summarizer] Summarized {len(messages_to_summarize)} messages "
            f"(indices {last_idx}-{summarize_end-1}). "
            f"New summary length: {len(new_summary)} chars. "
            f"Summarizer tokens: in={token_usage.input_tokens}, out={token_usage.output_tokens}"
        )

        history_update = []
        if existing_summary and (not summary_history or summary_history[-1] != existing_summary):
            history_update = [existing_summary]

        return {
            "summary": new_summary,
            "summary_history": history_update,
            "last_summarized_index": 0,  # Reset karena messages lama dihapus
            # Reset token counters setelah summarization
            # Hanya hitung token dari summarizer call ini sendiri sebagai baseline baru
            "total_input_tokens": token_usage.input_tokens,
            "total_output_tokens": token_usage.output_tokens,
            # Remove old messages via MessageOp
            "messages": [MessageOp(op="remove", indices=indices_to_remove)],
        }

    @staticmethod
    def _find_latest_turn_start(messages: list) -> int:
        """Cari index awal turn terbaru agar summarizer tidak memotong Q/A terakhir.

        Turn terbaru dianggap dimulai dari HumanMessage terakhir sampai akhir list.
        Jika tidak ditemukan HumanMessage, fallback ke menyisakan 2 message terakhir.
        """
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]

            if isinstance(msg, HumanMessage):
                return idx

            if isinstance(msg, dict):
                role = (msg.get("type") or msg.get("role") or "").lower()
                if role in ("human", "user"):
                    return idx

        return max(len(messages) - 2, 0)

    @staticmethod
    def _format_messages_for_summary(messages: list) -> str:
        """Format messages menjadi readable text untuk summarization prompt."""
        lines = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                content = msg.content or ""
                if content.startswith("["):
                    continue  # Skip log internal
                lines.append(f"Assistant: {content}")
            elif isinstance(msg, HumanMessage):
                content = msg.content or ""
                lines.append(f"User: {content}")
            elif isinstance(msg, dict):
                role = msg.get("type", msg.get("role", ""))  
                content = msg.get("content", "")
                if content and not content.startswith("["):
                    lines.append(f"{role.capitalize()}: {content}")
        return "\n".join(lines)


summarizerService = SummarizerService()


async def summarize(state: RAGState) -> dict:
    """Compatibility wrapper untuk node callback."""
    return await summarizerService(state)
