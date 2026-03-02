"""
Evaluasi Retriever — 100 Test Cases per Collection
===================================================
Library : ranx (ranking evaluation)
Metrik  : Hit Rate @K, Precision @K, Recall @K
Modes   : text, vector, hybrid
Output  : Excel per collection per mode + analisis akhir
"""

import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from ranx import Qrels, Run, evaluate
from retriever import TypesenseRetriever, simplify_hits, TYPESENSE_CLIENT

# ── Konfigurasi ─────────────────────────────────────────────────────
K = 5
MODES = ["text", "vector", "hybrid"]
METRICS = [f"hit_rate@{K}", f"precision@{K}", f"recall@{K}"]

# ═══════════════════════════════════════════════════════════════════
# Import test cases dari file terpisah
# ═══════════════════════════════════════════════════════════════════
from test_cases_100 import HOSPITAL_CASES, FAQ_CASES, DOCTOR_CASES

COLLECTIONS = {
    "hospitals": {
        "query_by": "hospital,embed_text",
        "cases": HOSPITAL_CASES,
    },
    "faqs": {
        "query_by": "prompt,embed_text",
        "cases": FAQ_CASES,
    },
    "doctors": {
        "query_by": "name,specialization_name,embed_text",
        "cases": DOCTOR_CASES,
    },
}

# ── Helper ──────────────────────────────────────────────────────────
def has_vector(col_name: str) -> bool:
    for c in TYPESENSE_CLIENT.collections.retrieve():
        if c["name"] == col_name:
            return any(f["name"] == "vector" for f in c["fields"])
    return False


def make_qrels(cases):
    return Qrels({qid: rel for qid, _, rel in cases})


def make_run(retriever, cases, mode, k):
    run_dict = {}
    for qid, query, _ in cases:
        try:
            raw = retriever.search(query, mode=mode, k=k)
            hits = simplify_hits(raw)
            run_dict[qid] = {str(h["id"]): float(k - i) for i, h in enumerate(hits)}
        except Exception as e:
            run_dict[qid] = {}
            print(f"    ⚠ {mode}: '{query[:40]}' → {e}")
    return Run(run_dict, name=mode.upper())


# ── Excel Export ────────────────────────────────────────────────────
def export_eval_to_excel(all_scores, collection_scores, filename=None):
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_100cases_{ts}.xlsx"

    wb = Workbook()

    # Styles
    hdr_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    hdr_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    hdr_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    mode_fills = {
        "text":   PatternFill(start_color="DAEEF3", end_color="DAEEF3", fill_type="solid"),
        "vector": PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid"),
        "hybrid": PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid"),
    }

    def style_header(ws, row=1):
        for cell in ws[row]:
            cell.font = hdr_font
            cell.fill = hdr_fill
            cell.alignment = hdr_align
            cell.border = thin_border

    def auto_width(ws):
        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 3, 60)

    # ── Sheet 1: Ringkasan per Collection ──
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["Evaluasi Retriever — 100 Test Cases per Collection"])
    ws1.merge_cells("A1:F1")
    ws1["A1"].font = Font(name="Calibri", bold=True, size=14, color="2F5496")
    ws1.append([f"K={K} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
    ws1.merge_cells("A2:F2")
    ws1.append([])

    headers = ["Collection", "Mode", "Hit Rate@5", "Precision@5", "Recall@5", "Time (s)"]
    ws1.append(headers)
    style_header(ws1, row=4)

    for col_name, modes_data in all_scores.items():
        for mode, s in modes_data.items():
            row = [col_name, mode.upper(), s["hit_rate"], s["precision"], s["recall"], s.get("time", 0)]
            ws1.append(row)
            r = ws1.max_row
            fill = mode_fills.get(mode)
            for c in range(1, len(row) + 1):
                cell = ws1.cell(row=r, column=c)
                cell.border = thin_border
                if fill: cell.fill = fill

    auto_width(ws1)

    # ── Sheet per Collection: detail per query ──
    for col_name, detail in collection_scores.items():
        ws = wb.create_sheet(col_name.capitalize())
        ws.append([f"Detail Evaluasi — {col_name.upper()} — 100 Query"])
        ws.merge_cells("A1:G1")
        ws["A1"].font = Font(name="Calibri", bold=True, size=13, color="2F5496")
        ws.append([])

        det_headers = ["No", "Query ID", "Query", "Mode", "Hits Found", "Relevant Found", "Status"]
        ws.append(det_headers)
        style_header(ws, row=3)

        for idx, entry in enumerate(detail, 1):
            row = [idx, entry["qid"], entry["query"][:60], entry["mode"].upper(),
                   entry["hits_found"], entry["relevant_found"],
                   "HIT" if entry["relevant_found"] > 0 else "MISS"]
            ws.append(row)
            r = ws.max_row
            fill = mode_fills.get(entry["mode"])
            for c in range(1, len(row) + 1):
                cell = ws.cell(row=r, column=c)
                cell.border = thin_border
                if fill: cell.fill = fill

        auto_width(ws)

    wb.save(filename)
    print(f"\n📊 Hasil disimpan ke: {filename}")
    return filename


# ── Evaluasi satu collection ────────────────────────────────────────
def eval_one(col_name, cfg):
    embedded = has_vector(col_name)
    modes = MODES if embedded else ["text"]

    qby = cfg["query_by"]
    if not embedded:
        qby = ",".join(f for f in qby.split(",") if f != "embed_text")

    n = len(cfg["cases"])
    print(f"\n{'━' * 65}")
    print(f"  {col_name.upper()} — {n} queries | K={K} | modes: {', '.join(modes)}")
    print(f"  query_by: {qby}")
    if not embedded:
        print("  ⚠ Belum di-embed → hanya TEXT search")
    print(f"{'━' * 65}")

    retriever = TypesenseRetriever(collection_name=col_name, query_by=qby, k=K)
    qrels = make_qrels(cfg["cases"])
    scores = {}
    detail_rows = []

    for m in modes:
        t0 = time.time()
        run = make_run(retriever, cfg["cases"], m, K)
        dt = time.time() - t0

        s = evaluate(qrels, run, METRICS)
        scores[m] = {
            "hit_rate":  round(s[METRICS[0]], 4),
            "precision": round(s[METRICS[1]], 4),
            "recall":    round(s[METRICS[2]], 4),
            "time":      round(dt, 1),
        }
        print(f"  {m.upper():<7} ({dt:5.1f}s)  "
              f"Hit Rate={scores[m]['hit_rate']:.4f}  "
              f"Precision={scores[m]['precision']:.4f}  "
              f"Recall={scores[m]['recall']:.4f}")

        # Collect detail per query
        for qid, query, expected_rels in cfg["cases"]:
            q_run = run.run.get(qid, {})
            hits_found = len(q_run)
            relevant_found = len(set(q_run.keys()) & set(expected_rels.keys()))
            detail_rows.append({
                "qid": qid, "query": query, "mode": m,
                "hits_found": hits_found, "relevant_found": relevant_found,
            })

    return scores, detail_rows


# ── Main ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    W = 65
    print(f"\n{'═' * W}")
    print(f"  EVALUASI RETRIEVER — 100 TEST CASES PER COLLECTION")
    print(f"  Text Search vs Vector Search vs Hybrid Search")
    print(f"  K={K} | Library: ranx | Collections: {len(COLLECTIONS)}")
    print(f"{'═' * W}")

    t0_global = time.time()
    all_scores = {}
    collection_details = {}

    for name, cfg in COLLECTIONS.items():
        scores, details = eval_one(name, cfg)
        all_scores[name] = scores
        collection_details[name] = details

    elapsed = time.time() - t0_global

    # Ringkasan
    print(f"\n{'═' * W}")
    print(f"  RINGKASAN EVALUASI — 100 CASES PER COLLECTION")
    print(f"{'═' * W}")
    print(f"  {'Collection':<12} {'Mode':<8} {'Hit Rate':>9} {'Precision':>10} {'Recall':>8} {'Time':>7}")
    print(f"  {'─' * 58}")
    for col, modes in all_scores.items():
        for mode, s in modes.items():
            print(f"  {col:<12} {mode:<8} {s['hit_rate']:>9.4f} "
                  f"{s['precision']:>10.4f} {s['recall']:>8.4f} {s['time']:>6.1f}s")
        print(f"  {'─' * 58}")

    # Export Excel
    excel_file = export_eval_to_excel(all_scores, collection_details)

    # JSON output
    out = {
        "config": {"k": K, "metrics": METRICS, "cases_per_collection": 100},
        "results": all_scores,
        "elapsed_seconds": round(elapsed, 1),
    }
    json_path = os.path.join(os.path.dirname(__file__), "evaluation_100cases.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n  JSON  : {json_path}")
    print(f"  Excel : {excel_file}")
    print(f"  Waktu : {elapsed:.1f}s")
    print(f"{'═' * W}\n")
