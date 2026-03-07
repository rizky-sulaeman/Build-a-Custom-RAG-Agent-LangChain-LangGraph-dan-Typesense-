"""
Token Tracker — Utility untuk ekstraksi token usage dari LLM response.

Mendukung berbagai provider (Ollama, OpenAI, dll) dengan fallback chain.
Tidak ada logic bisnis di sini, hanya utility extraction.
"""

from dataclasses import dataclass


@dataclass
class TokenUsage:
    """Hasil ekstraksi token usage dari LLM response."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


def extract_token_usage(llm_response) -> TokenUsage:
    """Ekstrak token usage dari response LLM apapun.

    Mencoba beberapa sumber metadata tergantung provider:
    1. usage_metadata (LangChain standard — OpenAI, Anthropic, dll)
    2. response_metadata (Ollama: prompt_eval_count/eval_count)
    3. Fallback ke 0 jika tidak tersedia

    Args:
        llm_response: AIMessage atau objek response dari LLM

    Returns:
        TokenUsage dengan input_tokens, output_tokens, total_tokens
    """
    input_tokens = 0
    output_tokens = 0

    # Strategi 1: usage_metadata (LangChain standard)
    usage_meta = getattr(llm_response, "usage_metadata", None)
    if usage_meta:
        if isinstance(usage_meta, dict):
            input_tokens = usage_meta.get("input_tokens", 0)
            output_tokens = usage_meta.get("output_tokens", 0)
        else:
            # Object-style (UsageMetadata class)
            input_tokens = getattr(usage_meta, "input_tokens", 0)
            output_tokens = getattr(usage_meta, "output_tokens", 0)

        if input_tokens or output_tokens:
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )

    # Strategi 2: response_metadata (Ollama-style)
    resp_meta = getattr(llm_response, "response_metadata", None)
    if resp_meta and isinstance(resp_meta, dict):
        input_tokens = resp_meta.get("prompt_eval_count", 0)
        output_tokens = resp_meta.get("eval_count", 0)

        if input_tokens or output_tokens:
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )

    # Strategi 3: token_usage nested di response_metadata (OpenAI-style)
    if resp_meta and isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage", {})
        if token_usage:
            input_tokens = token_usage.get("prompt_tokens", 0)
            output_tokens = token_usage.get("completion_tokens", 0)

            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )

    # Fallback: tidak ada info token
    return TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
