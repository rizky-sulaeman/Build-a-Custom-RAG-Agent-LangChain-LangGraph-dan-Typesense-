"""Typesense Benchmark — Text vs Vector vs Hybrid (docs v27.1)."""

import sys, os, json, time, statistics
sys.stdout.reconfigure(encoding="utf-8")

import typesense, ollama as lama

#  Config 
TS = typesense.Client({
    "nodes": [{"host": "localhost", "port": "8108", "protocol": "http"}],
    "api_key": os.getenv("TYPESENSE_API_KEY"),
    "connection_timeout_seconds": 10,
})
OL = lama.Client(host=os.getenv("OLLAMA_HOST", "https://boats-billing-kinds-detected.trycloudflare.com"))
MODEL   = os.getenv("EMBEDDING_MODEL", "hf.co/rizkysulaeman/Embedding-Gemma-300m-Healthcare:F16")
COL     = "hospitals"
QBY     = "hospital,embed_text"
VF      = "vector"
K       = 5
RUNS    = 3
ALPHA   = 0.8
EXCL    = "vector"

QUERIES = [
    "Siloam Hospitals Denpasar",
    "BIMC Kuta",
    "Rumah sakit di Bali",
    "Rumah sakit di Jakarta Selatan",
    "Rumah sakit di Kalimantan",
    "MRCCC",
    "SHBP",
    "Cari rumah sakit Siloam yang ada di Sulawesi",
    "Siloam paling timur di Indonesia",
    "Siloam di Bekasi",
    "Silom Hosptal Yogyakarta",
    "Rumah Sakit Putera Bahagia",
]

#  Core 
def _embed(text):
    return OL.embeddings(model=MODEL, prompt=text)["embedding"]

def _vq(emb, alpha=None):
    parts = f"{VF}:([{','.join(str(x) for x in emb)}], k:{K}"
    if alpha is not None:
        parts += f", alpha:{alpha}"
    return parts + ")"

def _search(query, mode, emb):
    if mode == "text":
        return TS.collections[COL].documents.search({
            "q": query, "query_by": QBY, "per_page": K, "exclude_fields": EXCL,
        })
    params = {
        "collection": COL, "per_page": K, "exclude_fields": EXCL,
        "q": "*" if mode == "vector" else query,
        "vector_query": _vq(emb) if mode == "vector" else _vq(emb, ALPHA),
    }
    if mode == "hybrid":
        params["query_by"] = QBY
        params["drop_tokens_threshold"] = 0
    return TS.multi_search.perform({"searches": [params]})["results"][0]

def _extract(result):
    hits = result.get("hits", [])
    m = {
        "search_time_ms": result.get("search_time_ms", -1),
        "found": result.get("found", 0),
        "hits": len(hits),
        "ids": [h["document"]["id"] for h in hits],
    }
    vd = [h["vector_distance"] for h in hits if h.get("vector_distance") is not None]
    if vd:
        m["avg_vdist"] = round(sum(vd) / len(vd), 6)
    return m

#  Runner 
def run():
    modes = ["text", "vector", "hybrid"]
    W, results = 95, []
    SEP = "═" * W

    print(f"\n{SEP}")
    print(f"  TYPESENSE BENCHMARK  |  col={COL}  k={K}  runs={RUNS}  alpha={ALPHA}")
    print(f"{SEP}\n")

    for i, q in enumerate(QUERIES, 1):
        t0 = time.perf_counter()
        emb = _embed(q)
        emb_ms = (time.perf_counter() - t0) * 1000

        row = {"id": i, "query": q, "embed_ms": round(emb_ms, 1), "modes": {}}
        print(f"  ┌─ Q{i:02d} \"{q}\"  (embed {emb_ms:.0f}ms)")

        for mode in modes:
            timings = []
            first = None
            for _ in range(RUNS):
                t1 = time.perf_counter()
                try:
                    raw = _search(q, mode, emb)
                    cli = (time.perf_counter() - t1) * 1000
                    met = _extract(raw)
                    met["client_ms"] = round(cli, 1)
                    timings.append(met)
                    if first is None:
                        first = met
                except Exception as e:
                    timings.append({"error": str(e)})

            valid = [t for t in timings if "error" not in t]
            if valid:
                svr = [v["search_time_ms"] for v in valid]
                cli = [v["client_ms"] for v in valid]
                agg = {
                    "server_ms": {"avg": round(statistics.mean(svr), 1), "min": min(svr), "max": max(svr)},
                    "client_ms": {"avg": round(statistics.mean(cli), 1)},
                    "found": first["found"], "hits": first["hits"], "ids": first["ids"],
                }
                if "avg_vdist" in first:
                    agg["avg_vdist"] = first["avg_vdist"]
                s = agg["server_ms"]
                print(f"  │  {mode:>7s}: srv={s['avg']:.0f}ms  cli={agg['client_ms']['avg']:.0f}ms  "
                      f"found={agg['found']}  hits={agg['hits']}")
            else:
                agg = {"error": timings[0].get("error", "unknown")}
                print(f"  │  {mode:>7s}: ERROR")
            row["modes"][mode] = agg

        print(f"  └{'─' * (W - 3)}\n")
        results.append(row)
    return results

#  Summary ─
def summary(results):
    modes = ["text", "vector", "hybrid"]
    W, SEP = 100, "═" * 100

    # Per-query table
    print(f"\n{SEP}")
    print(f"  {'Q':>3}  {'Query':<42s}  {'TEXT':>8}  {'VECTOR':>8}  {'HYBRID':>8}  (server ms)")
    print(f"  {'─' * (W - 4)}")
    for r in results:
        qs = r["query"][:40] + ".." if len(r["query"]) > 42 else r["query"]
        vals = [f"{r['modes'][m].get('server_ms', {}).get('avg', -1):.0f}" if "server_ms" in r["modes"][m] else "ERR" for m in modes]
        print(f"  {r['id']:>3}  {qs:<42s}  {vals[0]:>8}  {vals[1]:>8}  {vals[2]:>8}")

    # Aggregate
    print(f"\n{SEP}")
    print(f"  AGREGAT ({len(results)} queries × {RUNS} runs)")
    print(f"  {'─' * (W - 4)}")
    agg = {}
    for m in modes:
        sv = [r["modes"][m]["server_ms"]["avg"] for r in results if "server_ms" in r["modes"][m]]
        cl = [r["modes"][m]["client_ms"]["avg"] for r in results if "client_ms" in r["modes"][m]]
        agg[m] = {
            "avg_srv": round(statistics.mean(sv), 2) if sv else -1,
            "med_srv": round(statistics.median(sv), 2) if sv else -1,
            "avg_cli": round(statistics.mean(cl), 2) if cl else -1,
        }
    for label, key in [("Avg Server (ms)", "avg_srv"), ("Median Server (ms)", "med_srv"), ("Avg Client (ms)", "avg_cli")]:
        vals = {m: f"{agg[m][key]:.2f}" for m in modes}
        print(f"  {label:<25s}  {vals['text']:>8}  {vals['vector']:>8}  {vals['hybrid']:>8}")
    print(SEP)
    return agg

#  Main 
if __name__ == "__main__":
    # Warmup
    print("  Warmup...", end=" ")
    try:
        _search("test", "text", _embed("test"))
        e = _embed("test")
        _search("test", "vector", e)
        _search("test", "hybrid", e)
        print("OK\n")
    except Exception as ex:
        print(f"FAIL: {ex}\n")

    t0 = time.time()
    res = run()
    agg = summary(res)

    out = {"config": {"col": COL, "k": K, "runs": RUNS, "alpha": ALPHA, "model": MODEL}, "aggregate": agg, "details": res}
    path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n  Saved: {path}")
    print(f"  Done in {time.time() - t0:.1f}s\n")
