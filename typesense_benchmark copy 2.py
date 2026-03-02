"""
Typesense Search Benchmark
===========================
Benchmark performa 3 mode pencarian Typesense: Text, Vector, Hybrid.

Mengikuti dokumentasi resmi Typesense v27.1:
  - Text Search   : https://typesense.org/docs/27.1/api/search.html
  - Vector Search  : https://typesense.org/docs/27.1/api/vector-search.html#nearest-neighbor-vector-search
  - Hybrid Search  : https://typesense.org/docs/27.1/api/vector-search.html#hybrid-search

Metrik yang diukur:
  - search_time_ms : waktu proses pencarian di sisi server Typesense (built-in metric)
  - client_time_ms : waktu total dari sisi client (termasuk network + embedding)
  - found          : jumlah dokumen yang ditemukan
  - hits           : jumlah hasil yang dikembalikan (per_page / k)
  - vector_distance: jarak vektor rata-rata (untuk vector & hybrid)
  - text_match_score: skor text match rata-rata (untuk text & hybrid)
"""

import sys, os, json, time, statistics
sys.stdout.reconfigure(encoding="utf-8")

from typing import Any, Dict, List, Literal
import typesense
import ollama as lama

# ═══════════════════════════════════════════════════════════════════
# KONFIGURASI — Sesuai dokumentasi Typesense
# ═══════════════════════════════════════════════════════════════════
TYPESENSE_CLIENT = typesense.Client({
    "nodes": [{
        "host": os.getenv("TYPESENSE_HOST", "localhost"),
        "port": os.getenv("TYPESENSE_PORT", "8108"),
        "protocol": os.getenv("TYPESENSE_PROTOCOL", "http"),
    }],
    "api_key": os.getenv("TYPESENSE_API_KEY"),
    "connection_timeout_seconds": 10,
})

OLLAMA_CLIENT = lama.Client(
    host=os.getenv(
        "OLLAMA_HOST",
        "https://boats-billing-kinds-detected.trycloudflare.com",
    )
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "hf.co/rizkysulaeman/Embedding-Gemma-300m-Healthcare:F16",
)

# ═══════════════════════════════════════════════════════════════════
# KONFIGURASI BENCHMARK
# ═══════════════════════════════════════════════════════════════════
COLLECTION    = "hospitals"
QUERY_BY      = "hospital,embed_text"       # Field untuk text & hybrid search
VECTOR_FIELD  = "vector"                     # Nama field vektor di collection
PER_PAGE      = 5                            # Jumlah hasil per halaman (sesuai docs: default 10, max 250)
NUM_RUNS      = 3                            # Jumlah iterasi per query untuk stabilitas metrik
ALPHA_HYBRID  = 0.8                          # Bobot semantic dalam hybrid (docs default: 0.3 vector, 0.7 keyword)
EXCLUDE_FIELDS = "vector"                    # Optimisasi bandwidth — docs: exclude_fields untuk vector field

SearchMode = Literal["text", "vector", "hybrid"]

# ═══════════════════════════════════════════════════════════════════
# QUERIES BENCHMARK — 12 test case beragam
# ═══════════════════════════════════════════════════════════════════
BENCHMARK_QUERIES = [
    # Exact keyword
    {"id": 1,  "query": "Siloam Hospitals Denpasar",               "category": "Exact Keyword"},
    {"id": 2,  "query": "BIMC Kuta",                               "category": "Exact Keyword"},
    # Lokasi/wilayah
    {"id": 3,  "query": "Rumah sakit di Bali",                     "category": "Lokasi"},
    {"id": 4,  "query": "Rumah sakit di Jakarta Selatan",          "category": "Lokasi"},
    {"id": 5,  "query": "Rumah sakit di Kalimantan",               "category": "Lokasi"},
    # Alias
    {"id": 6,  "query": "MRCCC",                                   "category": "Alias"},
    {"id": 7,  "query": "SHBP",                                    "category": "Alias"},
    # Natural language
    {"id": 8,  "query": "Cari rumah sakit Siloam yang ada di Sulawesi", "category": "Natural Language"},
    {"id": 9,  "query": "Siloam paling timur di Indonesia",        "category": "Natural Language"},
    # Campuran
    {"id": 10, "query": "Siloam di Bekasi",                        "category": "Campuran"},
    # Typo
    {"id": 11, "query": "Silom Hosptal Yogyakarta",                "category": "Typo"},
    # Nama alternatif
    {"id": 12, "query": "Rumah Sakit Putera Bahagia",              "category": "Nama Alternatif"},
]


# ═══════════════════════════════════════════════════════════════════
# EMBEDDING — Sesuai pattern di retriever.py
# ═══════════════════════════════════════════════════════════════════
def embed_text(text: str) -> List[float]:
    """Generate embedding dari teks menggunakan OLLAMA."""
    return OLLAMA_CLIENT.embeddings(
        model=EMBEDDING_MODEL,
        prompt=text,
    )["embedding"]


# ═══════════════════════════════════════════════════════════════════
# SEARCH FUNCTIONS — Mengikuti format dokumentasi resmi Typesense
# ═══════════════════════════════════════════════════════════════════

def search_text(query: str) -> Dict[str, Any]:
    """
    Text Search (Keyword) — Docs: https://typesense.org/docs/27.1/api/search.html

    Format parameter sesuai dokumentasi:
      q            : query string
      query_by     : field yang dicari (comma-separated)
      per_page     : jumlah hasil per halaman
      exclude_fields: field yang tidak dikembalikan (optimisasi bandwidth)
    """
    return TYPESENSE_CLIENT.collections[COLLECTION].documents.search({
        "q": query,
        "query_by": QUERY_BY,
        "per_page": PER_PAGE,
        "exclude_fields": EXCLUDE_FIELDS,
    })


def search_vector(query: str, embedding: List[float]) -> Dict[str, Any]:
    """
    Vector Search (Nearest Neighbor) — Docs: https://typesense.org/docs/27.1/api/vector-search.html#nearest-neighbor-vector-search

    Format vector_query sesuai dokumentasi:
      vector_field_name:([v1,v2,...], k:N)

    Menggunakan multi_search endpoint (POST) karena vector query berukuran besar.
    Docs: "Since vector search queries tend to be large... we are using the multi_search
    end-point that sends the search parameters as a POST request body."
    """
    vector_query = "{}:([{}], k:{})".format(
        VECTOR_FIELD,
        ",".join(str(x) for x in embedding),
        PER_PAGE,
    )
    body = {
        "searches": [{
            "collection": COLLECTION,
            "q": "*",                           # Wildcard query — docs: "q: *" untuk pure vector search
            "vector_query": vector_query,
            "per_page": PER_PAGE,
            "exclude_fields": EXCLUDE_FIELDS,   # Docs: exclude vector field untuk network bandwidth optimization
        }]
    }
    result = TYPESENSE_CLIENT.multi_search.perform(body)
    return result["results"][0]


def search_hybrid(query: str, embedding: List[float]) -> Dict[str, Any]:
    """
    Hybrid Search (Keyword + Semantic) — Docs: https://typesense.org/docs/27.1/api/vector-search.html#hybrid-search

    Format sesuai dokumentasi:
      q             : query keyword (tetap dipakai untuk keyword matching)
      query_by      : field untuk text search + embedding field
      vector_query  : "vector_field:([v1,v2,...], k:N, alpha:A)"

    Rank fusion formula (docs):
      K = rank of document in keyword search
      S = rank of document in semantic search
      rank_fusion_score = (1-alpha) * K + alpha * S

    Alpha default docs: 0.3 untuk vector, 0.7 untuk keyword.
    Konfigurasi ini: alpha 0.8 (lebih berat ke semantic).

    Performance tip dari docs: "set drop_tokens_threshold: 0 as an additional search
    parameter to avoid redundant internal keyword searches" untuk query panjang.
    """
    vector_query = "{}:([{}], k:{}, alpha:{})".format(
        VECTOR_FIELD,
        ",".join(str(x) for x in embedding),
        PER_PAGE,
        ALPHA_HYBRID,
    )
    body = {
        "searches": [{
            "collection": COLLECTION,
            "q": query,
            "query_by": QUERY_BY,
            "vector_query": vector_query,
            "per_page": PER_PAGE,
            "exclude_fields": EXCLUDE_FIELDS,
            "drop_tokens_threshold": 0,     # Performance tip dari docs untuk hybrid
        }]
    }
    result = TYPESENSE_CLIENT.multi_search.perform(body)
    return result["results"][0]


# ═══════════════════════════════════════════════════════════════════
# EXTRACT METRICS dari respons Typesense
# ═══════════════════════════════════════════════════════════════════

def extract_metrics(result: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """
    Ekstrak metrik dari respons search Typesense.

    Docs — field respons yang digunakan:
      search_time_ms : waktu pencarian di server (built-in, sangat akurat)
      found          : jumlah total dokumen yang cocok
      out_of         : total dokumen di collection
      hits           : array hasil yang dikembalikan
      vector_distance: jarak cosine (0=identik, 2=sangat beda) — per hit
      text_match_info.score : skor text match — per hit
      hybrid_search_info.rank_fusion_score : skor fusi — per hit (hybrid only)
    """
    hits = result.get("hits", [])
    metrics = {
        "search_time_ms": result.get("search_time_ms", -1),
        "found": result.get("found", 0),
        "out_of": result.get("out_of", 0),
        "hits_count": len(hits),
        "result_ids": [h["document"]["id"] for h in hits],
    }

    # Text match scores
    text_scores = []
    for h in hits:
        info = h.get("text_match_info")
        if info and info.get("score"):
            try:
                text_scores.append(int(info["score"]))
            except (ValueError, TypeError):
                pass
    if text_scores:
        metrics["avg_text_match_score"] = sum(text_scores) / len(text_scores)
        metrics["max_text_match_score"] = max(text_scores)

    # Vector distances
    vec_dists = [h.get("vector_distance") for h in hits if h.get("vector_distance") is not None]
    if vec_dists:
        metrics["avg_vector_distance"] = round(sum(vec_dists) / len(vec_dists), 6)
        metrics["min_vector_distance"] = round(min(vec_dists), 6)
        metrics["max_vector_distance"] = round(max(vec_dists), 6)

    # Hybrid rank fusion scores
    fusion_scores = []
    for h in hits:
        hsi = h.get("hybrid_search_info")
        if hsi and hsi.get("rank_fusion_score") is not None:
            fusion_scores.append(hsi["rank_fusion_score"])
    if fusion_scores:
        metrics["avg_rank_fusion_score"] = round(sum(fusion_scores) / len(fusion_scores), 6)

    return metrics


# ═══════════════════════════════════════════════════════════════════
# BENCHMARK RUNNER
# ═══════════════════════════════════════════════════════════════════

def run_benchmark():
    """Jalankan benchmark lengkap untuk semua query × semua mode."""
    modes: list[SearchMode] = ["text", "vector", "hybrid"]
    all_results = []

    W = 100
    SEP = "═" * W

    print(f"\n{SEP}")
    print(f"  TYPESENSE SEARCH BENCHMARK")
    print(f"  Collection     : {COLLECTION}")
    print(f"  Query By       : {QUERY_BY}")
    print(f"  Vector Field   : {VECTOR_FIELD}")
    print(f"  Per Page (k)   : {PER_PAGE}")
    print(f"  Runs per Query : {NUM_RUNS}")
    print(f"  Alpha (Hybrid) : {ALPHA_HYBRID}")
    print(f"  Exclude Fields : {EXCLUDE_FIELDS}")
    print(f"  Embedding Model: {EMBEDDING_MODEL}")
    print(f"{SEP}\n")

    for bq in BENCHMARK_QUERIES:
        qid = bq["id"]
        query = bq["query"]
        category = bq["category"]

        print(f"  ┌─ Q{qid:02d} [{category}] \"{query}\"")

        # Pre-compute embedding sekali untuk vector & hybrid (agar adil)
        embed_start = time.perf_counter()
        embedding = embed_text(query)
        embed_ms = (time.perf_counter() - embed_start) * 1000

        print(f"  │  Embedding: {len(embedding)} dim, {embed_ms:.1f}ms")

        query_result = {
            "id": qid,
            "query": query,
            "category": category,
            "embedding_time_ms": round(embed_ms, 2),
            "embedding_dim": len(embedding),
            "modes": {},
        }

        for mode in modes:
            run_metrics_list = []

            for run_idx in range(NUM_RUNS):
                client_start = time.perf_counter()

                try:
                    if mode == "text":
                        raw = search_text(query)
                    elif mode == "vector":
                        raw = search_vector(query, embedding)
                    elif mode == "hybrid":
                        raw = search_hybrid(query, embedding)
                    else:
                        raise ValueError(f"Unknown mode: {mode}")

                    client_ms = (time.perf_counter() - client_start) * 1000
                    metrics = extract_metrics(raw, mode)
                    metrics["client_time_ms"] = round(client_ms, 2)
                    metrics["error"] = None
                    run_metrics_list.append(metrics)

                except Exception as e:
                    client_ms = (time.perf_counter() - client_start) * 1000
                    run_metrics_list.append({
                        "search_time_ms": -1,
                        "client_time_ms": round(client_ms, 2),
                        "error": str(e),
                    })

            # Agregasi dari NUM_RUNS iterasi
            valid_runs = [m for m in run_metrics_list if m.get("error") is None]
            if valid_runs:
                agg = {
                    "search_time_ms": {
                        "min": min(r["search_time_ms"] for r in valid_runs),
                        "max": max(r["search_time_ms"] for r in valid_runs),
                        "avg": round(statistics.mean(r["search_time_ms"] for r in valid_runs), 2),
                        "median": round(statistics.median(r["search_time_ms"] for r in valid_runs), 2),
                    },
                    "client_time_ms": {
                        "min": round(min(r["client_time_ms"] for r in valid_runs), 2),
                        "max": round(max(r["client_time_ms"] for r in valid_runs), 2),
                        "avg": round(statistics.mean(r["client_time_ms"] for r in valid_runs), 2),
                    },
                    "found": valid_runs[0].get("found", 0),
                    "out_of": valid_runs[0].get("out_of", 0),
                    "hits_count": valid_runs[0].get("hits_count", 0),
                    "result_ids": valid_runs[0].get("result_ids", []),
                    "runs": len(valid_runs),
                    "errors": len(run_metrics_list) - len(valid_runs),
                }
                # Skor rata-rata dari run pertama (stabil)
                for key in ("avg_text_match_score", "max_text_match_score",
                            "avg_vector_distance", "min_vector_distance", "max_vector_distance",
                            "avg_rank_fusion_score"):
                    if key in valid_runs[0]:
                        agg[key] = valid_runs[0][key]

                stms = agg["search_time_ms"]
                print(f"  │  {mode.upper():>7s}: server={stms['avg']:.0f}ms (min={stms['min']}, max={stms['max']})  "
                      f"client={agg['client_time_ms']['avg']:.0f}ms  "
                      f"found={agg['found']}  hits={agg['hits_count']}")
            else:
                agg = {
                    "search_time_ms": {"min": -1, "max": -1, "avg": -1, "median": -1},
                    "client_time_ms": {"min": -1, "max": -1, "avg": -1},
                    "runs": 0,
                    "errors": len(run_metrics_list),
                    "error_msg": run_metrics_list[0].get("error", "unknown"),
                }
                print(f"  │  {mode.upper():>7s}: ERROR — {agg.get('error_msg', 'unknown')}")

            query_result["modes"][mode] = agg

        print(f"  └{'─' * (W - 3)}\n")
        all_results.append(query_result)

    return all_results


# ═══════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════

def print_summary(results: list):
    """Cetak tabel ringkasan benchmark."""
    modes = ["text", "vector", "hybrid"]
    W = 110
    SEP = "═" * W

    # --- Tabel per query ---
    print(f"\n{SEP}")
    print(f"  TABEL BENCHMARK: search_time_ms (server-side, dari Typesense API response)")
    print(f"{SEP}")
    header = f"  {'Q':>3s}  {'Kategori':<18s}  {'Query':<35s}  {'TEXT (ms)':>10s}  {'VECTOR (ms)':>12s}  {'HYBRID (ms)':>12s}"
    print(header)
    print(f"  {'─' * (W - 4)}")

    for r in results:
        q_short = r["query"][:33] + ".." if len(r["query"]) > 35 else r["query"]
        cells = []
        for m in modes:
            stms = r["modes"][m]["search_time_ms"]
            if stms["avg"] >= 0:
                cells.append(f"{stms['avg']:.0f}")
            else:
                cells.append("ERR")
        print(f"  {r['id']:>3d}  {r['category']:<18s}  {q_short:<35s}  {cells[0]:>10s}  {cells[1]:>12s}  {cells[2]:>12s}")

    # --- Tabel client time ---
    print(f"\n{SEP}")
    print(f"  TABEL BENCHMARK: client_time_ms (end-to-end termasuk network)")
    print(f"{SEP}")
    header = f"  {'Q':>3s}  {'Kategori':<18s}  {'Query':<35s}  {'TEXT (ms)':>10s}  {'VECTOR (ms)':>12s}  {'HYBRID (ms)':>12s}"
    print(header)
    print(f"  {'─' * (W - 4)}")

    for r in results:
        q_short = r["query"][:33] + ".." if len(r["query"]) > 35 else r["query"]
        cells = []
        for m in modes:
            ctms = r["modes"][m]["client_time_ms"]
            if ctms["avg"] >= 0:
                cells.append(f"{ctms['avg']:.0f}")
            else:
                cells.append("ERR")
        print(f"  {r['id']:>3d}  {r['category']:<18s}  {q_short:<35s}  {cells[0]:>10s}  {cells[1]:>12s}  {cells[2]:>12s}")

    # --- Agregat keseluruhan ---
    print(f"\n{SEP}")
    print(f"  RINGKASAN AGREGAT KESELURUHAN ({len(results)} queries × {NUM_RUNS} runs)")
    print(f"{SEP}")
    print(f"  {'Metrik':<35s}  {'TEXT':>12s}  {'VECTOR':>12s}  {'HYBRID':>12s}")
    print(f"  {'─' * (W - 4)}")

    agg_data = {}
    for m in modes:
        server_times = []
        client_times = []
        total_found = []
        for r in results:
            stms = r["modes"][m]["search_time_ms"]
            ctms = r["modes"][m]["client_time_ms"]
            if stms["avg"] >= 0:
                server_times.append(stms["avg"])
            if ctms["avg"] >= 0:
                client_times.append(ctms["avg"])
            if "found" in r["modes"][m]:
                total_found.append(r["modes"][m]["found"])

        agg_data[m] = {
            "avg_server": round(statistics.mean(server_times), 2) if server_times else -1,
            "median_server": round(statistics.median(server_times), 2) if server_times else -1,
            "min_server": round(min(server_times), 2) if server_times else -1,
            "max_server": round(max(server_times), 2) if server_times else -1,
            "p95_server": round(sorted(server_times)[int(len(server_times) * 0.95)] if server_times else -1, 2),
            "avg_client": round(statistics.mean(client_times), 2) if client_times else -1,
            "avg_found": round(statistics.mean(total_found), 1) if total_found else -1,
        }

    def _fmt(v):
        return f"{v:.2f}" if v >= 0 else "N/A"

    for label, key in [
        ("Avg Server Time (ms)", "avg_server"),
        ("Median Server Time (ms)", "median_server"),
        ("Min Server Time (ms)", "min_server"),
        ("Max Server Time (ms)", "max_server"),
        ("P95 Server Time (ms)", "p95_server"),
        ("Avg Client Time (ms)", "avg_client"),
        ("Avg Documents Found", "avg_found"),
    ]:
        vals = {m: _fmt(agg_data[m][key]) for m in modes}
        print(f"  {label:<35s}  {vals['text']:>12s}  {vals['vector']:>12s}  {vals['hybrid']:>12s}")

    print(f"{SEP}\n")

    return agg_data


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    start_total = time.time()

    # Warmup: 1 pencarian per mode untuk menghindari cold start bias
    print("  Warmup...")
    try:
        _ = search_text("test")
        emb = embed_text("test")
        _ = search_vector("test", emb)
        _ = search_hybrid("test", emb)
        print("  Warmup selesai.\n")
    except Exception as e:
        print(f"  Warmup error: {e}\n")

    results = run_benchmark()
    agg = print_summary(results)

    # Simpan hasil lengkap ke JSON
    output = {
        "config": {
            "collection": COLLECTION,
            "query_by": QUERY_BY,
            "vector_field": VECTOR_FIELD,
            "per_page": PER_PAGE,
            "num_runs": NUM_RUNS,
            "alpha_hybrid": ALPHA_HYBRID,
            "exclude_fields": EXCLUDE_FIELDS,
            "embedding_model": EMBEDDING_MODEL,
        },
        "aggregate": agg,
        "details": results,
    }
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_total
    print(f"  Hasil disimpan ke: {out_path}")
    print(f"  Total waktu benchmark: {elapsed:.1f} detik\n")
