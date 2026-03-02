# Node 2: Orchestrator (Routing Layer)
# ════════════════════════════════════════════════════════════════════
# Tugas:
#   - Menerima hasil analisis dari Node 1 (intents, entities, normalized_queries)
#   - Memutuskan agent mana yang dipanggil berdasarkan intent & entity
#   - Multi-agent routing jika query memang kompleks
#
# Prinsip Optimal:
#   - Jangan jalankan semua agent → hanya yang relevan
#   - Routing berdasarkan intent & entity dari analyze_query
#   - Multi-agent hanya jika query memang cross-domain
#   - Contoh:
#     "Jam buka RS Harapan Bunda?" → hospital saja
#     "Dokter jantung terbaik di Jakarta?" → doctor saja
#     "Apa itu BPJS?" → faq saja
#     "Dokter jantung di RS X?" → doctor + hospital

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agen.Schema import RoutingDecision, RAGState
from agen.model_config import response_model

"""
Node kedua dalam workflow RAG multi-agent: Orchestrator.

Routing logic:
1. Ambil intents dari analyze_query (sudah multi-intent capable)
2. Validasi routing: pastikan hanya agent yang diperlukan yang dipanggil
3. Jika analyze_query sudah memberikan intents yang jelas → gunakan langsung (tanpa model)
4. Jika ada ambiguitas atau perlu re-route → panggil model untuk fine-tune routing

Strategi:
- Single intent → route ke 1 agent saja
- Multi intent → route ke semua agent yang diminta
- Fallback ke faq jika tidak ada intent yang jelas
"""

ORCHESTRATOR_SYSTEM_PROMPT = """\
You are a routing orchestrator for a multi-agent healthcare RAG system.
Based on the analyzed query, decide which agents should be called.

Available agents:
- "faq": for general questions, procedures, costs, registration, operational info
- "doctor": for doctor/specialist search, medical professionals
- "hospital": for hospital locations, addresses, branches, facilities

Rules:
- Route to ONE or MORE agents based on the query's actual needs.
- Do NOT route to all agents unless the query genuinely spans all categories.
- If the query is about a doctor at a specific hospital → ["doctor", "hospital"]
- If the query is about hospital operational info → ["hospital"] or ["faq"] depending on specificity
- If the query is about a medical procedure → ["faq"]
- If the query is about finding a specialist → ["doctor"]
- If unsure, route to ["faq"] as fallback.

Current analysis:
Intent(s): {intents}
Normalized queries: {normalized_queries}
Entities: {entities}
Reasoning from analyzer: {analysis_reasoning}

Output MUST be valid JSON with EXACTLY these two fields:
- "target_agents": list of agent names to call, e.g. ["faq", "doctor"]
- "reasoning": string explaining why these agents were chosen

Example output:
{{"target_agents": ["doctor", "hospital"], "reasoning": "User asks about a doctor at a specific hospital."}}

Do NOT use other field names like "agents" or "targets". Use "target_agents" and "reasoning" ONLY."""


def orchestrator_node(state: RAGState) -> dict:
    """Node 2: Orchestrator — route ke agent yang tepat.

    Strategi efisien:
    - Jika intent TUNGGAL dan jelas → gunakan langsung (fast path, tanpa model)
    - Jika multi-intent (≥2) atau intents kosong → panggil model untuk validasi routing
    - Ini memastikan query kompleks mendapatkan reasoning dari model
    """
    intents = state.get("intents", [])
    normalized_queries = state.get("normalized_queries", {})
    entities = state.get("entities", {})
    analysis_reasoning = state.get("analysis_reasoning", "")

    # ── Fast path: HANYA jika intent tunggal dan jelas ──────────────
    # Multi-intent (≥2) selalu masuk model path untuk validasi routing
    if len(intents) == 1:
        intent_to_node = {
            "faq": "faq",
            "doctor": "doctor",
            "hospital": "hospital",
        }
        targets = [intent_to_node[i] for i in intents if i in intent_to_node]

        if targets:
            reasoning = (
                f"Routing berdasarkan single intent dari analyze_query: {intents}. "
                f"Entities: {entities}. No model call needed."
            )
            return {
                "routing_targets": targets,
                "routing_reasoning": reasoning,
                "messages": [AIMessage(content=(
                    f"[Orchestrator] FAST PATH → targets={targets} | reason={reasoning}"
                ))],
            }

    # ── Slow path: model-based routing (fallback) ──────────────────
    prompt = ORCHESTRATOR_SYSTEM_PROMPT.format(
        intents=intents,
        normalized_queries=normalized_queries,
        entities=entities,
        analysis_reasoning=analysis_reasoning,
    )

    structured_model = response_model.with_structured_output(RoutingDecision)

    try:
        decision: RoutingDecision = structured_model.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=state["user_query"]),
        ])
        targets = decision.target_agents if decision.target_agents else ["faq"]
        reasoning = decision.reasoning
    except Exception as e:
        # Model returned wrong field names (e.g. "agents" instead of "target_agents")
        # Fallback: use intents from analyze_query directly
        intent_to_node = {"faq": "faq", "doctor": "doctor", "hospital": "hospital"}
        targets = [intent_to_node[i] for i in intents if i in intent_to_node] or ["faq"]
        reasoning = (
            f"Model structured output failed ({type(e).__name__}). "
            f"Falling back to intents from analyze_query: {intents}."
        )

    return {
        "routing_targets": targets,
        "routing_reasoning": reasoning,
        "messages": [AIMessage(content=(
            f"[Orchestrator] MODEL PATH → targets={targets} | reason={reasoning}"
        ))],
    }
