"""
Evaluasi Akhir Retriever — Text vs Vector vs Hybrid
====================================================
Library : ranx (ranking evaluation)
Metrik  : Hit Rate @K, Avg Precision @K, Avg Recall @K

Collections: hospitals (embedded), faqs (text-only), doctors (text-only)

NOTE:
  - faqs & doctors belum memiliki vector embedding di Typesense
  - Untuk collection tanpa embedding, hanya TEXT search yang bisa dievaluasi
  - Jalankan rag_index.py untuk meng-embed faqs & doctors jika ingin
    evaluasi lengkap 3 mode
"""

"""
NDCG (Normalized Discounted Cumulative Gain) dan MRR (Mean Reciprocal Rank) 
adalah metrik evaluasi yang digunakan dalam pengujian komponen retrieval 
(pengambilan informasi) pada sistem RAG (Retrieval-Augmented Generation). 
Kedua metrik ini mengukur seberapa baik sistem menemukan dokumen atau konteks
yang relevan dari database.

1. Hit Rate @K
Hit Rate @K mengukur seberapa sering sistem berhasil menemukan setidaknya satu dokumen relevan
dalam top-K hasil retrieval.
Fokus: Apakah sistem bisa menemukan dokumen relevan dalam jumlah terbatas (K teratas).
Cara kerja: Jika ada setidaknya satu dokumen relevan dalam top-K,
hit rate untuk query tersebut adalah 1, jika tidak maka 0. 
Hit Rate @K adalah rata-rata dari nilai ini untuk semua query.



1. MRR (Mean Reciprocal Rank) 
MRR mengukur efektivitas sistem berdasarkan posisi dokumen relevan pertama yang ditemukan. 
Fokus: Menemukan satu jawaban benar sesegera mungkin.
Cara kerja: Jika dokumen relevan ada di peringkat 1, skornya 1. Jika di peringkat 2, skornya 1/2, dan seterusnya. MRR adalah rata-rata dari skor ini untuk semua kueri.
Kapan digunakan: Ketika hanya satu dokumen atau jawaban yang relevan yang dibutuhkan.
Kelemahan: Mengabaikan dokumen relevan lainnya yang berada di posisi lebih rendah. 

2. NDCG (Normalized Discounted Cumulative Gain)
NDCG mengukur kualitas seluruh urutan hasil pengambilan. 
Coralogix
Coralogix
Fokus: Memberikan penalti jika dokumen relevan muncul di posisi bawah, dan menghargai sistem yang menempatkan dokumen paling relevan di posisi teratas.
Cara kerja: Menggunakan skala relevansi bertingkat (tidak hanya relevan/tidak relevan) dan memberikan diskon (discounting) skor berdasarkan posisi dokumen.
Kapan digunakan: Ketika ada beberapa dokumen relevan, dan urutan relevansinya penting.

1. Precision (Presisi) dalam RAG
Precision mengukur akurasi dari dokumen yang diambil oleh sistem. Metrik ini menjawab pertanyaan: "Dari semua dokumen yang diambil (di-retrieve), seberapa banyak 
yang benar-benar relevan dengan kueri pengguna?". 
Tujuan: Mengurangi "kebisingan" atau informasi tidak relevan (noise) yang masuk ke LLM.
Implikasi: Precision yang rendah berarti sistem mengambil banyak dokumen yang tidak relevan, yang dapat membingungkan LLM dan menyebabkan jawaban yang salah atau bertele-tele.
Pengukuran: Seringkali diukur dengan Precision@k, yaitu jumlah dokumen relevan dalam 
hasil teratas dibagi dengan jumlah dokumen yang diambil (k). 

2. Recall dalam RAG
Recall mengukur kelengkapan informasi yang ditemukan. Metrik ini menjawab pertanyaan: "Dari semua dokumen relevan yang ada di database, seberapa banyak 
yang berhasil ditemukan oleh sistem". 
Tujuan: Memastikan tidak ada informasi penting yang terlewatkan.
Implikasi: Recall yang rendah berarti sistem melewatkan informasi krusial, yang menyebabkan jawaban tidak lengkap atau tidak tepat.
Pengukuran: Sering diukur dengan Recall@k, yaitu jumlah dokumen relevan yang ditemukan dalam 
hasil teratas dibagi total dokumen relevan yang ada.



"""

import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from ranx import Qrels, Run, evaluate, compare
from retriever import TypesenseRetriever, simplify_hits, TYPESENSE_CLIENT
from test_cases_100 import HOSPITAL_CASES,FAQ_CASES,DOCTOR_CASES

#  Konfigurasi ─
K = 5   # Ambil top-5 agar precision lebih bermakna
MODES = ["text", "vector", "hybrid"]
METRICS = [f"hit_rate@{K}", f"precision@{K}", f"recall@{K}",
           f"ndcg@{K}", f"mrr@{K}"]

# GROUND TRUTH (Qrels)
# Format: (query_id, query_text, {doc_id: relevance})

COLLECTIONS = {
    "hospitals": {
        # text_query_by: pure BM25 tanpa embed_text
        "text_query_by": "hospital,hospital_2,alias,city,province,district",
        # query_by: untuk vector & hybrid (termasuk embed_text)
        "query_by": "hospital,hospital_2,alias,city,province,embed_text",
        "cases": HOSPITAL_CASES,
    },
    "faqs": {
        "text_query_by": "prompt,completion",
        "query_by": "prompt,completion,embed_text",
        "cases": FAQ_CASES,
    },
    # "doctors": {
    
    #     # sehingga hybrid benar-benar berbeda dari text
    #     "text_query_by": "name,specialization_name,sub_specialization_name,hospital_names",
    #     # query_by: untuk hybrid (embed_text memberikan konteks semantik)
    #     "query_by": "name,specialization_name,sub_specialization_name,embed_text",
    #     "cases": DOCTOR_CASES,
    # },
}

#  Helper 
def _normalize_cases(cases):
    normalized = []
    for i, item in enumerate(cases):
        if isinstance(item, str):
            normalized.append((f"q{i+1:03d}", item, {}))
        else:
            normalized.append(item)
    return normalized


def has_vector(col_name: str) -> bool:
    for c in TYPESENSE_CLIENT.collections.retrieve():
        if c["name"] == col_name:
            return any(f["name"] == "vector" for f in c["fields"])
    return False


def make_qrels(cases):
    """Buat Qrels dari cases yang memiliki ground truth (rel dict non-kosong)."""
    cases = _normalize_cases(cases)
    filtered = {qid: rel for qid, _, rel in cases if rel}
    if not filtered:
        return None
    return Qrels(filtered)


def make_run(retriever, cases, mode, k):
    cases = _normalize_cases(cases)
    run_dict = {}
    for qid, query, _ in cases:
        try:
            raw = retriever.search(query, mode=mode, k=k)
            hits = simplify_hits(raw)
            run_dict[qid] = {str(h["id"]): float(k - i) for i, h in enumerate(hits)}
        except Exception as e:
            run_dict[qid] = {}
            print(f"     {mode}: '{query[:30]}' → {e}")
    return Run(run_dict, name=mode.upper())


def _overlap_stats(runs):
    """Hitung rata-rata overlap (Jaccard) antar mode search."""
    if len(runs) < 2:
        return {}
    overlaps = {}
    names = [r.name for r in runs]
    qids = list(runs[0].run.keys())
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            pair = f"{names[i]} vs {names[j]}"
            jaccards = []
            for qid in qids:
                set_a = set(runs[i].run[qid].keys()) if qid in runs[i].run else set()
                set_b = set(runs[j].run[qid].keys()) if qid in runs[j].run else set()
                if set_a or set_b:
                    jaccards.append(len(set_a & set_b) / len(set_a | set_b))
            overlaps[pair] = round(sum(jaccards) / len(jaccards), 4) if jaccards else 0.0
    return overlaps


def _build_pooled_qrels(runs, exclude_idx=None):
    """
    Bangun pseudo-ground-truth dari hasil semua mode.
    Jika exclude_idx diberikan (Leave-One-Out), mode tersebut TIDAK
    diikutsertakan ke pool — sehingga evaluasi tidak bias.
    """
    pool = {}  # {qid: {doc_id: vote_count}}
    for i, run in enumerate(runs):
        if i == exclude_idx:
            continue
        for qid, docs in run.run.items():
            pool.setdefault(qid, {})
            for doc_id in docs:
                pool[qid][doc_id] = pool[qid].get(doc_id, 0) + 1
    # Hanya masukkan qid yang punya dokumen
    filtered = {qid: rels for qid, rels in pool.items() if rels}
    if not filtered:
        return None
    return Qrels(filtered)


def eval_one(col_name, cfg):
    embedded = has_vector(col_name)
    modes = MODES if embedded else ["text"]

    qby = cfg["query_by"]
    text_qby = cfg.get("text_query_by", qby)  # BM25-only fields untuk text mode

    if not embedded:
        # Hapus embed_text dari semua query_by saat belum di-embed
        qby = ",".join(f for f in qby.split(",") if f != "embed_text")
        text_qby = ",".join(f for f in text_qby.split(",") if f != "embed_text")

    normalized_cases = _normalize_cases(cfg["cases"])
    n = len(normalized_cases)
    has_gt = any(rel for _, _, rel in normalized_cases)

    print(f"\n{'━' * 65}")
    print(f"  {col_name.upper()} — {n} queries | K={K} | modes: {', '.join(modes)}")
    print(f"  text_query_by : {text_qby}")
    print(f"  hybrid_query_by: {qby}")
    if not embedded:
        print("   Belum di-embed → hanya TEXT search")
    # if not has_gt:
    #     print("  ℹ Tanpa manual ground truth → pooling-based evaluation")
    # print(f"{'━' * 65}")

    #  Pass 1: Jalankan semua mode & kumpulkan Run 
    manual_qrels = make_qrels(normalized_cases) if has_gt else None
    runs, run_times = [], []

    for m in modes:
        cur_qby = text_qby if m == "text" else qby
        retriever = TypesenseRetriever(collection_name=col_name, query_by=cur_qby, k=K)
        t0 = time.time()
        run = make_run(retriever, normalized_cases, m, K)
        dt = time.time() - t0
        runs.append(run)
        run_times.append(dt)

    #  Pass 2: Tentukan Qrels (manual atau LOO-pooled) 
    #  Leave-One-Out: evaluasi mode i menggunakan pool dari mode LAIN saja
    #  Ini mencegah hasil identik antara VECTOR dan HYBRID
    qrels_per_mode = {}
    shared_qrels = manual_qrels  # untuk compare() nanti

    for idx, m in enumerate(modes):
        if manual_qrels is not None:
            qrels_per_mode[idx] = manual_qrels
        elif len(runs) >= 2:
            qrels_per_mode[idx] = _build_pooled_qrels(runs, exclude_idx=idx)
        else:
            # Hanya 1 mode → fallback pool dari dirinya sendiri
            qrels_per_mode[idx] = _build_pooled_qrels(runs)

    # Shared qrels untuk compare() (pakai pool semua mode)
    if shared_qrels is None and len(runs) >= 1:
        shared_qrels = _build_pooled_qrels(runs)

    #  Pass 3: Evaluasi tiap mode ─
    scores = {}
    for idx, m in enumerate(modes):
        run = runs[idx]
        dt = run_times[idx]

        non_empty = sum(1 for v in run.run.values() if v)
        avg_hits = (sum(len(v) for v in run.run.values()) / n) if n else 0

        qrels = qrels_per_mode.get(idx)
        if qrels is not None:
            s = evaluate(qrels, run, METRICS, make_comparable=True)
            scores[m] = {
                "hit_rate":  round(s[METRICS[0]], 4),
                "precision": round(s[METRICS[1]], 4),
                "recall":    round(s[METRICS[2]], 4),
                "ndcg":      round(s[METRICS[3]], 4),
                "mrr":       round(s[METRICS[4]], 4),
                "avg_hits":  round(avg_hits, 2),
                "coverage":  round(non_empty / n, 4) if n else 0,
            }
            print(f"  {m.upper():<7} ({dt:5.1f}s)  "
                  f"P={scores[m]['precision']:.4f}  "
                  f"R={scores[m]['recall']:.4f}  "
                  f"NDCG={scores[m]['ndcg']:.4f}  "
                  f"MRR={scores[m]['mrr']:.4f}")
        else:
            scores[m] = {
                "avg_hits":  round(avg_hits, 2),
                "coverage":  round(non_empty / n, 4) if n else 0,
            }
            print(f"  {m.upper():<7} ({dt:5.1f}s)  "
                  f"Coverage={scores[m]['coverage']:.4f}  "
                  f"Avg Hits={scores[m]['avg_hits']:.2f}")


    if len(runs) > 1:
        overlaps = _overlap_stats(runs)
        if overlaps:
            print(f"\n  Overlap (Jaccard) antar mode:")
            for pair, val in overlaps.items():
                print(f"    {pair}: {val:.4f}")

        if shared_qrels is not None:
            print(f"\n  Perbandingan Statistik (Paired t-Test, α=0.05):")
            print(compare(qrels=shared_qrels, runs=runs, metrics=METRICS, max_p=0.05, make_comparable=True))

    return scores


#  Main 
if __name__ == "__main__":
    W = 65
    print(f"\n{'═' * W}")
    print(f"  EVALUASI AKHIR RETRIEVER")
    print(f"  Text Search vs Vector Search vs Hybrid Search")
    print(f"  K={K} | Library: ranx | Collections: {len(COLLECTIONS)}")
    print(f"{'═' * W}")

    t0 = time.time()
    results = {}

    for name, cfg in COLLECTIONS.items():
        results[name] = eval_one(name, cfg)

    elapsed = time.time() - t0

    # Ringkasan
    print(f"\n{'═' * W}")
    print(f"  RINGKASAN EVALUASI")
    print(f"{'═' * W}")
    print(f"  {'Collection':<12} {'Mode':<8} {'Precision':>10} {'Recall':>8} {'NDCG':>8} {'MRR':>8}")
    print(f"  {'─' * 60}")
    for col, modes in results.items():
        for mode, s in modes.items():
            pr = s.get('precision', '-')
            rc = s.get('recall', '-')
            nd = s.get('ndcg', '-')
            mr = s.get('mrr', '-')
            pr_s = f"{pr:>10.4f}" if isinstance(pr, float) else f"{pr:>10}"
            rc_s = f"{rc:>8.4f}" if isinstance(rc, float) else f"{rc:>8}"
            nd_s = f"{nd:>8.4f}" if isinstance(nd, float) else f"{nd:>8}"
            mr_s = f"{mr:>8.4f}" if isinstance(mr, float) else f"{mr:>8}"
            print(f"  {col:<12} {mode:<8} {pr_s} {rc_s} {nd_s} {mr_s}")
        print(f"  {'─' * 60}")

    # JSON output
    out = {"config": {"k": K, "metrics": METRICS}, "results": results,
           "elapsed_seconds": round(elapsed, 1)}
    path = os.path.join(os.path.dirname(__file__), "evaluation_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n  File  : {path}")
    print(f"  Waktu : {elapsed:.1f}s")
    print(f"{'═' * W}\n")
