from agen.lib_import import *
"""
Simplified RAG Agent Flow

LLM hanya dipanggil di 2 tempat:
1. Analyze Query — intent detection, normalisasi, entity extraction
2. Generate Answer — jawab berdasarkan context retrieval

Flow:
  User Query
   → analyze_query (LLM: intent + normalisasi)
   → [Jika relevan] retrieval node(s) secara paralel (FAQ / Doctor / Hospital)
   → merge_node (gabung hasil, tanpa LLM)
   → generate_answer (LLM: jawab berdasarkan context)
   → Final Response

  [Jika tidak relevan] 
   → analyze_query → generate_answer (LLM jawab tanpa context)
"""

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


def format_context(node_results: list) -> str:
    """Format node results menjadi context string untuk prompt.

    Mengelompokkan hasil per source node dan menampilkan konten relevan.
    """
    if not node_results:
        return "(Tidak ada context yang tersedia)"

    parts = []
    for nr in node_results:
        node_name = nr.get("node_name", "unknown")
        source = nr.get("source", node_name)
        hits = nr.get("results", [])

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


def generate_answer(state: RAGState) -> dict:
    """Node: Generate final answer menggunakan Generated Knowledge prompting.

    Logic:
    1. Jika tidak relevan (intents kosong) → LLM jawab tanpa context
    2. Jika ada node_results → format context + panggil LLM
    """
    node_results = state.get("node_results", [])
    intents = state.get("intents", [])

    #  Format context 
    if "no_relevant" not in intents and node_results:
        context = format_context(node_results)
    else:
        context = "(Tidak ada context yang tersedia)"

    #  Generate answer with LLM 
    prompt = GENERATE_SYSTEM_PROMPT.format(context=context)

    result = response_model.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=state["user_query"]),
    ])

    return {
        "final_answer": result.content,
        "messages": [AIMessage(content=(
            f"[GenerateAnswer] Generated answer | "
            f"intents={intents} | context_nodes={len(node_results)}"
        ))],
    }


"""
Graph Builder (Simplified)

Flow:
  User Query
   → analyze_query (LLM)
   → [Jika relevan] routing_node → retrieval node(s) secara paralel
   → merge_node (merge hasil)
   → generate_answer (LLM)
   → Final Response
"""
def build_graph():
    """Build dan compile simplified LangGraph RAG workflow."""
    workflow = StateGraph(RAGState)

    #  Tambahkan semua node 
    workflow.add_node("analyze_query", analyze_query)
    workflow.add_node("routing_node", routing_passthrough)
    workflow.add_node("faq_node", faq_node)
    workflow.add_node("doctor_node", doctor_node)
    workflow.add_node("hospital_node", hospital_node)
    workflow.add_node("merge_node", merge_node)
    workflow.add_node("generate_answer", generate_answer)

    #  Edge: START → analyze_query
    workflow.add_edge(START, "analyze_query")

    #  Conditional edge: analyze_query → routing_node ATAU generate_answer
    workflow.add_conditional_edges(
        "analyze_query",
        route_after_analyze,
        {"routing_node": "routing_node", "generate_answer": "generate_answer"},
    )

    #  Conditional edge: routing_node → retrieval node(s) secara paralel
    workflow.add_conditional_edges(
        "routing_node",
        route_to_nodes,
        ["faq_node", "doctor_node", "hospital_node"],
    )

    #  Edge: semua retrieval nodes → merge_node
    workflow.add_edge("faq_node", "merge_node")
    workflow.add_edge("doctor_node", "merge_node")
    workflow.add_edge("hospital_node", "merge_node")

    #  Edge: merge_node → generate_answer
    workflow.add_edge("merge_node", "generate_answer")

    #  Edge: generate_answer → END
    workflow.add_edge("generate_answer", END)

    return workflow.compile()


# Graph di-compile sekali di awal, lalu dipakai ulang untuk setiap pertanyaan.
graph = build_graph()



# Entry Point — Testing


TEST_QUERIES = [
    "Dimana lokasi Siloam Hospitals Yogyakarta? dan dokter nya siapa saja",                                         
    "Bagaimana cara daftar rawat jalan?", 
    "kenapa ronaldo keluar dari man united",  # query tidak relevan → LLM jawab tanpa context        
    #"Alamat RS Siloam Surabaya?",   
    #"Dokter psikolog anak dan bagaimana cara konsultasi?",               
    # "Jam buka RS Siloam Surabaya dan fasilitasnya apa saja?",                         
    # "Bagaimana cara daftar ke dokter spesialis jantung di RS Siloam Jakarta?",                  
    # "loksi rumah sakit Siliam di Jogja",                               
    # "rehabilitasi medik",
    # "Siapa Ronaldo pemain real madrid"
    # "siliam"    
    #"Berapa total rumah sakit Siloam di Indonesia?", 
    #"Berapa banyak pasien yang sudah ditangani oleh Siloam Hospitals tahun ini?",  
    #"saya mau tanya kalau misalnya saya punya keluhan sakit kepala terus menerus dan mual sudah 3 hari apakah harus ke dokter saraf atau dokter penyakit dalam dan rumah sakitnya yang mana ya yang bagus di daerah jakarta selatan?",
    "Saya mau daftar konsultasi ke dokter spesialis jantung di RS Siloam terdekat dari Bandung, bagaimana prosedurnya dan apakah bisa pakai BPJS?",
]


if __name__ == "__main__":
    for query in TEST_QUERIES:
        print(f"\n{'='*60}")
        print(f"  QUERY: {query}")
        print(f"{'='*60}")

        result = graph.invoke({"user_query": query})

        # Print flow Messages dari messages
        print("\n Flow Messages ")
        for msg in result.get("messages", []):
            if hasattr(msg, "content"):
                print(f"  {msg.content}")

        print(f"\n Final Answer ")
        print(f"  {result.get('final_answer', 'N/A')}")

        #  Print Retrieval Results Table (setelah generate answer) 
        node_results = result.get("node_results", [])
        if node_results:
            all_hits = []
            for nr in node_results:
                all_hits.extend(nr.get("results", []))
            print_results_table(all_hits, node_results)
        print()
