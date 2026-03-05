"""
Node 4: Merge Results (Simplified)

Tugas:
    1. Merge hasil dari semua retrieval nodes
    2. Deduplicate jika multi-node
    3. Langsung kirim ke generate answer
"""

from langchain_core.messages import AIMessage
from agen.Schema import RAGState


def print_results_table(hits: list, node_results: list):
    """Print tabel hasil retrieval ke console untuk debugging.

    Menampilkan:
    - Header dengan info node(s)
    - Tabel per-hit: rank, source, vector_distance, fusion_score, content preview
    """
    print(f"\n{'═'*100}")
    print(f"  RETRIEVAL RESULTS TABLE")
    print(f"{'═'*100}")

    # Info per node
    for nr in node_results:
        hit_count = len(nr.get("results", []))
        print(f"  Node: {nr.get('node_name', '?'):<12} | source: {nr.get('source', 'N/A'):<22} | hits: {hit_count}")
    print()

    # Header tabel
    print(f"  {'Rank':<5} {'Source':<12} {'VecDist':<12} {'Fusion':<12} {'Content Preview'}")
    print(f"  {'─'*5} {'─'*12} {'─'*12} {'─'*12} {'─'*45}")

    for i, hit in enumerate(hits, 1):
        source = hit.get("source_node", hit.get("source_collection", "?"))

        # Vector distance
        vd = hit.get("vector_distance")
        vd_str = f"{float(vd):.4f}" if vd is not None else "N/A"

        # Fusion score = 1 - vector_distance
        if vd is not None:
            try:
                fusion = max(0.0, 1.0 - float(vd))
                fusion_str = f"{fusion:.4f}"
            except (ValueError, TypeError):
                fusion_str = "N/A"
        else:
            fusion_str = "N/A"

        # Content preview (max 45 chars)
        content = hit.get("content", "") or ""
        details = hit.get("details", {}) or {}
        if content:
            preview = content[:45].replace("\n", " ").replace("\r", "")
        elif details:
            preview = ", ".join(f"{k}={v}" for k, v in list(details.items())[:3])[:45]
        else:
            preview = "(empty)"

        print(f"  {i:<5} {source:<12} {vd_str:<12} {fusion_str:<12} {preview}")

    print(f"{'═'*100}\n")


def merge_node(state: RAGState) -> dict:
    """Node 4: Merge — tag source info pada hits dari semua retrieval nodes.

    PENTING: node_results menggunakan operator.add (append-style),
    jadi merge_node TIDAK boleh return node_results kembali ke state
    karena akan menyebabkan duplikasi.

    Logic:
    1. Tag setiap hit dengan source_node dan source_collection (in-place)
    2. Return hanya messages (untuk debugging)
    """
    node_results = state.get("node_results", [])

    if not node_results:
        return {
            "messages": [AIMessage(content="[Merge] No retrieval results to merge.")],
        }

    # Tag setiap hit dengan source info (in-place, dict mutable)
    for nr in node_results:
        node_name = nr.get("node_name", "unknown")
        source = nr.get("source", "")
        for hit in nr.get("results", []):
            hit["source_node"] = node_name
            hit["source_collection"] = source

    total_hits = sum(len(nr.get("results", [])) for nr in node_results)
    nodes_info = ", ".join(nr.get("node_name", "?") for nr in node_results)

    return {
        "messages": [AIMessage(content=(
            f"[Merge] nodes=[{nodes_info}] | total_hits={total_hits}"
        ))],
    }

