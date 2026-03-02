"""
Test Case Perbandingan 3 Mode Pencarian Typesense: TEXT, VECTOR, HYBRID.
Menjalankan 12 test case terhadap collection 'hospitals' dan menghasilkan
laporan akurasi dalam format JSON + tabel ringkasan.
"""

import sys, json, os, time
sys.stdout.reconfigure(encoding="utf-8")

from retriever import TypesenseRetriever, simplify_hits, _embed

# ═══════════════════════════════════════════════════════════════════
# KONFIGURASI
# ═══════════════════════════════════════════════════════════════════
COLLECTION = "hospitals"
QUERY_BY   = "hospital,embed_text"
K          = 5

# ═══════════════════════════════════════════════════════════════════
# TEST CASES
# Setiap test case punya:
#   - id         : nomor unik
#   - category   : kategori jenis query
#   - query      : pertanyaan yang diuji
#   - expected   : list ID dokumen yang SEHARUSNYA muncul di top-K
#   - reasoning  : alasan kenapa expected tersebut benar
# ═══════════════════════════════════════════════════════════════════
TEST_CASES = [
    # --- Kategori 1: Query Exact Keyword (nama RS persis) ---
    {
        "id": 1,
        "category": "Exact Keyword",
        "query": "Siloam Hospitals Denpasar",
        "expected": ["17"],
        "reasoning": "Nama RS persis ada di data, harus muncul di posisi teratas.",
    },
    {
        "id": 2,
        "category": "Exact Keyword",
        "query": "BIMC Kuta",
        "expected": ["1"],
        "reasoning": "Nama RS BIMC Kuta persis match dengan ID 1.",
    },

    # --- Kategori 2: Query Lokasi / Wilayah ---
    {
        "id": 3,
        "category": "Lokasi / Wilayah",
        "query": "Rumah sakit di Bali",
        "expected": ["1", "2", "17"],
        "reasoning": "Ada 3 RS di Provinsi Bali: BIMC Kuta (1), BIMC Nusa Dua (2), Siloam Denpasar (17).",
    },
    {
        "id": 4,
        "category": "Lokasi / Wilayah",
        "query": "Rumah sakit di Jakarta Selatan",
        "expected": ["3", "9", "28", "39"],
        "reasoning": "MRCCC Semanggi (3), SH ASRI (9), SH Mampang (28), SH TB Simatupang (39) berada di Jakarta Selatan.",
    },
    {
        "id": 5,
        "category": "Lokasi / Wilayah",
        "query": "Rumah sakit di Kalimantan",
        "expected": ["10", "12", "33"],
        "reasoning": "SH Balikpapan (10, Kaltim), SH Banjarmasin (12, Kalsel), SH Palangkaraya (33, Kalteng).",
    },

    # --- Kategori 3: Query Alias / Singkatan ---
    {
        "id": 6,
        "category": "Alias",
        "query": "MRCCC",
        "expected": ["3"],
        "reasoning": "MRCCC adalah alias dari MRCCC Siloam Hospitals Semanggi (ID 3).",
    },
    {
        "id": 7,
        "category": "Alias",
        "query": "SHBP",
        "expected": ["10"],
        "reasoning": "SHBP adalah alias dari Siloam Hospitals Balikpapan (ID 10).",
    },

    # --- Kategori 4: Query Natural Language / Semantik ---
    {
        "id": 8,
        "category": "Natural Language",
        "query": "Cari rumah sakit Siloam yang ada di Sulawesi",
        "expected": ["16", "27", "29", "32"],
        "reasoning": "SH Buton (16, Sulawesi Tenggara), SH Makassar (27, Sulsel), SH Manado (29, Sulut), SH Paal Dua (32, Sulut).",
    },
    {
        "id": 9,
        "category": "Natural Language",
        "query": "Siloam paling timur di Indonesia",
        "expected": ["8"],
        "reasoning": "Siloam Hospitals Ambon (ID 8) berada di Maluku, paling timur secara geografis.",
    },

    # --- Kategori 5: Query Campuran (Nama + Lokasi) ---
    {
        "id": 10,
        "category": "Campuran",
        "query": "Siloam di Bekasi",
        "expected": ["13", "14", "37"],
        "reasoning": "SH Bekasi Sepanjang Jaya (13), SH Bekasi Timur (14), SH Sentosa (37, juga di Bekasi).",
    },

    # --- Kategori 6: Query Typo / Penulisan Tidak Sempurna ---
    {
        "id": 11,
        "category": "Typo",
        "query": "Silom Hosptal Yogyakarta",
        "expected": ["40"],
        "reasoning": "Meski ada typo, yang dimaksud jelas Siloam Hospitals Yogyakarta (ID 40).",
    },

    # --- Kategori 7: Query Nama Kedua (Hospital_2) ---
    {
        "id": 12,
        "category": "Nama Alternatif",
        "query": "Rumah Sakit Putera Bahagia",
        "expected": ["35"],
        "reasoning": "Hospital_2 dari Siloam Hospitals Putera Bahagia (ID 35) = 'RUMAH SAKIT PUTERA BAHAGIA'.",
    },
]


# ═══════════════════════════════════════════════════════════════════
# HELPER: Hitung metrik akurasi
# ═══════════════════════════════════════════════════════════════════
def calc_metrics(retrieved_ids: list[str], expected_ids: list[str]):
    """
    Precision@K  : berapa persen dari hasil yg memang relevan
    Recall       : berapa persen dari expected yg berhasil ditemukan
    Hit          : apakah setidaknya 1 expected muncul di hasil
    """
    ret_set = set(retrieved_ids)
    exp_set = set(expected_ids)
    tp = len(ret_set & exp_set)
    precision = tp / len(ret_set) if ret_set else 0.0
    recall    = tp / len(exp_set) if exp_set else 0.0
    hit       = 1 if tp > 0 else 0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "hit": hit, "tp": tp}


# ═══════════════════════════════════════════════════════════════════
# JALANKAN SEMUA TEST
# ═══════════════════════════════════════════════════════════════════
def run_all_tests():
    retriever = TypesenseRetriever(collection_name=COLLECTION, query_by=QUERY_BY, k=K)
    modes = ["text", "vector", "hybrid"]
    all_results = []

    W = 90
    SEP = "═" * W

    print(f"\n{SEP}")
    print(f"  RETRIEVER COMPARISON TEST — {len(TEST_CASES)} Test Cases × {len(modes)} Modes")
    print(f"  Collection: {COLLECTION} | Query By: {QUERY_BY} | Top-K: {K}")
    print(f"{SEP}\n")

    for tc in TEST_CASES:
        tc_result = {
            "id": tc["id"],
            "category": tc["category"],
            "query": tc["query"],
            "expected": tc["expected"],
            "reasoning": tc["reasoning"],
            "modes": {},
        }

        print(f"  ┌─ TC#{tc['id']:02d} [{tc['category']}]")
        print(f"  │  Query: \"{tc['query']}\"")
        print(f"  │  Expected IDs: {tc['expected']}")

        for mode in modes:
            try:
                raw = retriever.search(tc["query"], mode=mode)
                hits = simplify_hits(raw)
                retrieved_ids = [h["id"] for h in hits]
                metrics = calc_metrics(retrieved_ids, tc["expected"])

                tc_result["modes"][mode] = {
                    "retrieved_ids": retrieved_ids,
                    "metrics": metrics,
                    "error": None,
                    "top_results": [
                        {
                            "id": h["id"],
                            "content": (h.get("content") or "")[:120],
                            "text_match_score": h.get("text_match_score"),
                            "vector_distance": round(h["vector_distance"], 6) if h.get("vector_distance") else None,
                        }
                        for h in hits[:3]
                    ],
                }

                status = "✓" if metrics["hit"] else "✗"
                print(f"  │  {mode.upper():>7s}: [{status}] IDs={retrieved_ids[:5]}  P={metrics['precision']:.2f} R={metrics['recall']:.2f}")

            except Exception as e:
                tc_result["modes"][mode] = {
                    "retrieved_ids": [],
                    "metrics": {"precision": 0, "recall": 0, "hit": 0, "tp": 0},
                    "error": str(e),
                    "top_results": [],
                }
                print(f"  │  {mode.upper():>7s}: [ERROR] {e}")

        print(f"  └{'─' * (W - 3)}\n")
        all_results.append(tc_result)

    return all_results


def print_summary_table(results):
    """Cetak tabel ringkasan akhir."""
    modes = ["text", "vector", "hybrid"]
    W = 110
    SEP = "═" * W

    # --- Tabel per test case ---
    print(f"\n{SEP}")
    print(f"  TABEL HASIL PER TEST CASE")
    print(f"{SEP}")
    header = f"  {'TC':>3s}  {'Kategori':<20s}  {'Query':<35s}  {'TEXT':^10s}  {'VECTOR':^10s}  {'HYBRID':^10s}"
    print(header)
    print(f"  {'─' * (W - 4)}")

    for r in results:
        q_short = r["query"][:33] + ".." if len(r["query"]) > 35 else r["query"]
        cells = []
        for m in modes:
            met = r["modes"][m]["metrics"]
            sym = "✓" if met["hit"] else "✗"
            cells.append(f"{sym} R={met['recall']:.2f}")
        print(f"  {r['id']:>3d}  {r['category']:<20s}  {q_short:<35s}  {cells[0]:^10s}  {cells[1]:^10s}  {cells[2]:^10s}")

    # --- Aggregate ---
    print(f"\n{SEP}")
    print(f"  RINGKASAN AGREGAT")
    print(f"{SEP}")
    print(f"  {'Metrik':<30s}  {'TEXT':>10s}  {'VECTOR':>10s}  {'HYBRID':>10s}")
    print(f"  {'─' * (W - 4)}")

    total = len(results)
    for label, key in [("Hit Rate (%)", "hit"), ("Avg Precision", "precision"), ("Avg Recall", "recall")]:
        vals = {}
        for m in modes:
            values = [r["modes"][m]["metrics"][key] for r in results]
            if key == "hit":
                vals[m] = f"{sum(values) / total * 100:.1f}%"
            else:
                vals[m] = f"{sum(values) / total:.4f}"
        print(f"  {label:<30s}  {vals['text']:>10s}  {vals['vector']:>10s}  {vals['hybrid']:>10s}")

    print(f"{SEP}\n")

    # Return aggregate for JSON
    agg = {}
    for m in modes:
        hits_vals = [r["modes"][m]["metrics"]["hit"] for r in results]
        prec_vals = [r["modes"][m]["metrics"]["precision"] for r in results]
        rec_vals  = [r["modes"][m]["metrics"]["recall"] for r in results]
        agg[m] = {
            "hit_rate": round(sum(hits_vals) / total, 4),
            "avg_precision": round(sum(prec_vals) / total, 4),
            "avg_recall": round(sum(rec_vals) / total, 4),
        }
    return agg


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    start = time.time()
    results = run_all_tests()
    aggregate = print_summary_table(results)

    # Simpan hasil lengkap ke JSON
    output = {
        "config": {
            "collection": COLLECTION, "query_by": QUERY_BY, "k": K,
            "total_test_cases": len(TEST_CASES),
        },
        "aggregate": aggregate,
        "details": results,
    }
    out_path = os.path.join(os.path.dirname(__file__), "test_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start
    print(f"  Hasil disimpan ke: {out_path}")
    print(f"  Waktu eksekusi  : {elapsed:.1f} detik\n")
