from agen.lib_import import *
# Semua dependency inti (LangGraph, schema state, node agent, model chat, dll)
# diimpor dari satu pintu agar file flow ini tetap ringkas.


# ═══════════════════════════════════════════════════════════════════
# Node 5: Generate Answer (Generated Knowledge Prompting)
# ═══════════════════════════════════════════════════════════════════
# Teknik: Generated Knowledge prompting — model menghasilkan background
# knowledge dulu, baru menjawab.
# Context masuk ke SystemMessage, question masuk ke HumanMessage.
#
# Knowledge Base Merger:
#   - 1 agent → langsung pakai context
#   - Multi-agent → gabungkan lalu lakukan final reasoning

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

Retrieved context from multiple agents:
{context}"""


def _format_context(aggregated_results: list) -> str:
    """Format aggregated results menjadi context string untuk prompt.

    Mengelompokkan hasil per source agent dan menampilkan konten relevan.
    """
    if not aggregated_results:
        return "(Tidak ada context yang tersedia)"

    # Group by source agent
    by_agent = {}
    for hit in aggregated_results:
        agent = hit.get("source_agent", "unknown")
        if agent not in by_agent:
            by_agent[agent] = []
        by_agent[agent].append(hit)

    parts = []
    for agent, hits in by_agent.items():
        source_label = hits[0].get("source_collection", agent) if hits else agent
        parts.append(f"\n Source: {source_label} ")
        for i, hit in enumerate(hits[:5], 1):  # Max 5 per agent agar context tidak terlalu panjang
            content = hit.get("content", "")
            details = hit.get("details", {})
            score = hit.get("fusion_score", 0)

            if content:
                parts.append(f"[{i}] (score: {score:.4f}) {content}")
            if details:
                # Tampilkan detail relevan (nama dokter, RS, dll)
                detail_str = ", ".join(f"{k}: {v}" for k, v in details.items() if v)
                if detail_str:
                    parts.append(f"    Details: {detail_str}")

    return "\n".join(parts)


def generate_answer(state: RAGState) -> dict:
    """Node 5: Generate final answer menggunakan Generated Knowledge prompting.

    Logic:
    1. Jika needs_orchestrator=False → gunakan direct_answer dari analyze_query
    2. Jika ada aggregated_results → format context + panggil model
    3. Jika tidak ada results → fallback response
    """
    # ── Shortcut: direct answer (query tidak relevan domain) ────────
    if not state.get("needs_orchestrator", True):
        direct = state.get("direct_answer", "")
        if direct:
            return {
                "final_answer": direct,
                "messages": [AIMessage(content="[GenerateAnswer] Direct answer (no retrieval needed)")],
            }

    # ── Format context dari aggregated results ──────────────────────
    aggregated = state.get("aggregated_results", [])
    context = _format_context(aggregated)

    if not aggregated:
        fallback = (
            "Maaf, saya tidak menemukan informasi yang cukup untuk menjawab pertanyaan Anda "
            "berdasarkan data yang tersedia. Silakan hubungi customer service Siloam Hospitals "
            "untuk informasi lebih lanjut."
        )
        return {
            "final_answer": fallback,
            "messages": [AIMessage(content="[GenerateAnswer] No results → fallback response")],
        }

    # ── Generate answer with model ─────────────────────────────────
    prompt = GENERATE_SYSTEM_PROMPT.format(context=context)

    result = response_model.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=state["user_query"]),
    ])

    return {
        "final_answer": result.content,
        "messages": [AIMessage(content=(
            f"[GenerateAnswer] Generated answer from {len(aggregated)} results"
        ))],
    }


# ═══════════════════════════════════════════════════════════════════
# Routing Functions (Conditional Edges)
# ═══════════════════════════════════════════════════════════════════

def route_after_analyze(state: RAGState) -> str:
    """Conditional edge setelah analyze_query.

    Jika needs_orchestrator=False → langsung ke generate_answer (skip orchestrator + agents)
    Jika needs_orchestrator=True → ke orchestrator_node
    """
    if not state.get("needs_orchestrator", True):
        return "generate_answer"
    return "orchestrator_node"


def route_to_agents(state: RAGState) -> List[str]:
    """Conditional edge setelah orchestrator.

    Mengembalikan list node agent yang harus dipanggil berdasarkan routing_targets.
    Mapping: "faq" → "faq_agent_node", "doctor" → "doctor_agent_node", dll.
    Fallback ke faq_agent_node jika tidak ada target valid.
    """
    targets = state.get("routing_targets", [])
    node_map = {
        "faq": "faq_agent_node",
        "doctor": "doctor_agent_node",
        "hospital": "hospital_agent_node",
    }

    nodes = [node_map[t] for t in targets if t in node_map]
    return nodes if nodes else ["faq_agent_node"]  # Fallback


# ═══════════════════════════════════════════════════════════════════
# Graph Builder
# ═══════════════════════════════════════════════════════════════════
# Flow:
#   User Query
#   → analyze_query (lightweight decision layer)
#   → [Jika perlu] orchestrator_node (routing layer)
#   → agent(s) secara paralel (FAQ / Doctor / Hospital)
#   → aggregation_node (merge & weighted fusion)
#   → generate_answer (Generated Knowledge prompting)
#   → Final Response
#
# PENTING:
#   - Tidak semua query masuk ke orchestrator (query non-domain di-shortcut)
#   - Tidak semua agent dipanggil (routing berdasarkan intent)
#   - Evaluation & fallback tidak over-trigger (confidence-based)
#   - Ranking tidak double-process (rerank_hybrid_matches=True di Typesense)

def build_graph():
    """Build dan compile LangGraph multi-agent RAG workflow."""
    workflow = StateGraph(RAGState)

    # ── Tambahkan semua node ────────────────────────────────────────
    workflow.add_node("analyze_query", analyze_query)
    workflow.add_node("orchestrator_node", orchestrator_node)
    workflow.add_node("faq_agent_node", faq_agent_node)
    workflow.add_node("doctor_agent_node", doctor_agent_node)
    workflow.add_node("hospital_agent_node", hospital_agent_node)
    workflow.add_node("aggregation_node", aggregation_node)
    workflow.add_node("generate_answer", generate_answer)

    # ── Edge: START → analyze_query ─────────────────────────────────
    workflow.add_edge(START, "analyze_query")

    # ── Conditional edge: analyze_query → orchestrator ATAU generate_answer
    # Jika query tidak relevan domain → langsung ke generate_answer (skip semua)
    # Jika query relevan → ke orchestrator untuk routing
    workflow.add_conditional_edges(
        "analyze_query",
        route_after_analyze,
        {"orchestrator_node": "orchestrator_node", "generate_answer": "generate_answer"},
    )

    # ── Conditional edge: orchestrator → agent(s) secara paralel
    # Fan-out berdasarkan routing_targets dari orchestrator
    workflow.add_conditional_edges(
        "orchestrator_node",
        route_to_agents,
        ["faq_agent_node", "doctor_agent_node", "hospital_agent_node"],
    )

    # ── Edge: semua agent → aggregation_node
    workflow.add_edge("faq_agent_node", "aggregation_node")
    workflow.add_edge("doctor_agent_node", "aggregation_node")
    workflow.add_edge("hospital_agent_node", "aggregation_node")

    # ── Edge: aggregation_node → generate_answer
    workflow.add_edge("aggregation_node", "generate_answer")

    # ── Edge: generate_answer → END
    workflow.add_edge("generate_answer", END)

    return workflow.compile()


# Graph di-compile sekali di awal, lalu dipakai ulang untuk setiap pertanyaan.
graph = build_graph()


# ═══════════════════════════════════════════════════════════════════
# Entry Point — Testing
# ═══════════════════════════════════════════════════════════════════

TEST_QUERIES = [
    # "Dimana lokasi Siloam Hospitals Yogyakarta? dan dokter nya siapa saja",                                         # doctor + hospital
    # "Kapan Jadwal praktek dokter spesialis jantung di RS Siloam Jakarta?",                                               # doctor + hospital
    # "Dr. bedah saraf terbaik",           
    # "Alamat RS Siloam Surabaya?",   
    # "Dokter psikolog anak dan bagaimana cara konsultasi?",               
    # "Jam buka RS Siloam Surabaya dan fasilitasnya apa saja?",                         
    # "Bagaimana cara daftar ke dokter spesialis jantung di RS Siloam Jakarta?",                  
    # "loksi rumh sakit Siliam di Jogja",                               
    # "rehabilitasi medik",       
    # "saya mau tanya kalau misalnya saya punya keluhan sakit kepala terus menerus dan mual sudah 3 hari apakah harus ke dokter saraf atau dokter penyakit dalam dan rumah sakitnya yang mana ya yang bagus di daerah jakarta selatan?",
    # "Saya mau daftar konsultasi ke dokter spesialis jantung di RS Siloam terdekat dari Bandung, bagaimana prosedurnya dan apakah bisa pakai BPJS?",  # faq + doctor + hospital → 3 agents + model calls
]


if __name__ == "__main__":
    for query in TEST_QUERIES:
        print(f"\n{'='*60}")
        print(f"  QUERY: {query}")
        print(f"{'='*60}")

        result = graph.invoke({"user_query": query})

        # Print flow trace dari messages
        print("\n Flow Trace ")
        for msg in result.get("messages", []):
            if hasattr(msg, "content"):
                print(f"  {msg.content}")

        print(f"\n Final Answer ")
        print(f"  {result.get('final_answer', 'N/A')}")
        print()
