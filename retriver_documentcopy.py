"""Membandingkan tiga mode pencarian Typesense: TEXT, VECTOR, HYBRID."""

import sys
from datetime import datetime
sys.stdout.reconfigure(encoding="utf-8")

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from retriever import TypesenseRetriever, simplify_hits, _embed
W = 80
SEP, THIN = "═" * W, "─" * W
MODE_LABELS = {
    "text":   "TEXT SEARCH (Keyword)",
    "vector": "VECTOR SEARCH (Semantic)",
    "hybrid": "HYBRID SEARCH (Keyword + Semantic)",
}

def _print_error(error):
    """Cetak pesan error pencarian."""
    print(f"\n  ⚠ ERROR: {type(error).__name__}: {error}\n{THIN}")


def _format_vector(preview, dim):
    """Format vector preview ringkas."""
    if not preview:
        return "(tidak ada vector)"
    nums = ", ".join(f"{v:.4f}" for v in preview)
    return f"[{nums}, ...] ({dim} dimensi)"


def _score_lines(hit):
    """Ekstrak baris skor relevansi dari hit."""
    lines = []
    if (s := hit.get("text_match_score")) is not None:
        lines.append(f"Text Match Score : {s}")
    if (d := hit.get("vector_distance")) is not None:
        lines.append(f"Vector Distance  : {d:.6f}")
    info = hit.get("hybrid_info")
    if isinstance(info, dict) and (rf := info.get("rank_fusion_score")) is not None:
        lines.append(f"Rank Fusion Score: {rf:.6f}")
    return lines or ["Score : (tidak tersedia)"]


def _print_hit(i, h, mode="text"):
    """Cetak satu hasil pencarian."""
    end = f"  └{'─' * (W - 3)}\n"
    print(f"  ┌─ Hasil #{i}")
    print(f"  │  ID: {h.get('id', '-')}")

    # Konten (potong jika > 200 karakter)
    if content := h.get("content", ""):
        display = content[:200] + "..." if len(content) > 200 else content
        print(f"  │  Konten: {display}")

    # Embed text (hanya untuk vector/hybrid)
    if mode in ("vector", "hybrid") and (et := h.get("embed_text", "")):
        et_display = et[:200] + "..." if len(et) > 200 else et
        # print(f"  │  Embed Text: {et_display}")

    # # Detail fields
    # if details := h.get("details"):
    #     print(f"  │\n  │   Detail:")
    #     for k, v in details.items():
    #         if v is None or v == "":
    #             continue
    #         label = k.replace("_", " ").title()
    #         val = ", ".join(str(x) for x in v) if isinstance(v, list) else v
    #         print(f"  │     {label:.<25s} {val}")

    # # Metadata
    # if (meta := h.get("metadata")) and isinstance(meta, dict):
    #     print(f"  │\n  │    Metadata:")
    #     for k, v in meta.items():
    #         print(f"  │     {k}: {v}")

    # Skor relevansi
    print(f"  │\n  │   Skor Relevansi:")
    for line in _score_lines(h):
        print(f"  │     {line}")

    # Vector preview
    if h.get("vector_preview"):
        print(f"  │\n  │   Vector: {_format_vector(h['vector_preview'], h['vector_dim'])}")

    print(end)


def pretty_print_hits(label, hits, query, *, error=None, query_embedding=None):
    """Cetak hasil pencarian dalam format terstruktur."""
    mode = MODE_LABELS.get(label, label.upper())
    print(f"\n{SEP}\n  {mode}\n  Query: \"{query}\"\n{SEP}")

    # Tampilkan embedding query untuk vector/hybrid
    if label in ("vector", "hybrid") and query_embedding:
        preview = _format_vector(query_embedding[:5], len(query_embedding))
        print(f"  Query Embedding: {preview}")

    if error is not None:
        return _print_error(error)
    if not hits:
        print(f"\n    Tidak ada hasil ditemukan untuk query \"{query}\"\n{THIN}")
        return

    print(f"   Ditemukan {len(hits)} hasil\n")
    for i, h in enumerate(hits, 1):
        _print_hit(i, h, mode=label)


def run_search_safe(retriever, query, mode):
    """Jalankan pencarian; kembalikan (hits, error)."""
    try:
        return simplify_hits(retriever.search(query, mode=mode)), None
    except Exception as e:
        return [], e


def print_summary(results):
    """Cetak ringkasan perbandingan hasil pencarian untuk satu query."""
    print(f"\n{SEP}\n   RINGKASAN PERBANDINGAN\n{SEP}")
    print(f"  {'Mode':<25s} {'Jumlah Hasil':>15s}  {'Status':>10s}")
    print(f"  {THIN}")
    for mode, (hits, err) in results.items():
        name = MODE_LABELS.get(mode, mode).split("(")[0].strip()
        count = str(len(hits)) if err is None else "-"
        status = " OK" if err is None else " Error"
        print(f"  {name:<25s} {count:>15s}  {status:>10s}")
    print(SEP)


def _top1_label(hits, err):
    """Ambil label ringkas dari hasil #1: 'ID: konten singkat'."""
    if err is not None:
        return "ERR"
    if not hits:
        return "-"
    h = hits[0]
    doc_id = h.get("id", "?")
    # Ambil nama RS dari konten (format: "Rumah Sakit: NAMA. ...")
    content = h.get("content", "")
    name = content.split(".")[0].replace("Rumah Sakit: ", "") if content else "?"
    return f"#{doc_id} {name[:25]}"


def print_aggregate_summary(all_results, queries):
    """Cetak ringkasan agregat semua query di akhir — fokus pada TOP-1 RESULT."""
    WW = 140  # Wider for top-1 columns

    # ── Tabel 1: Jumlah hasil (seperti sebelumnya) ──
    print(f"\n{'═' * WW}")
    print(f"   RINGKASAN AGREGAT — {len(queries)} QUERY")
    print(f"{'═' * WW}\n")

    header = f"  {'No':<4s} {'Query':<45s} {'Text':>6s} {'Vector':>8s} {'Hybrid':>8s}"
    print(header)
    print(f"  {'─' * (WW - 4)}")

    totals = {"text": 0, "vector": 0, "hybrid": 0}
    errors = {"text": 0, "vector": 0, "hybrid": 0}

    for idx, (query, results) in enumerate(zip(queries, all_results), 1):
        row = f"  {idx:<4d} {query[:43]:<45s}"
        for mode in ("text", "vector", "hybrid"):
            hits, err = results[mode]
            if err is not None:
                row += f" {'ERR':>6s}"
                errors[mode] += 1
            else:
                row += f" {len(hits):>6d}"
                totals[mode] += len(hits)
        print(row)

    print(f"  {'─' * (WW - 4)}")
    total_row = f"  {'':4s} {'TOTAL':<45s}"
    for mode in ("text", "vector", "hybrid"):
        total_row += f" {totals[mode]:>6d}"
    print(total_row)

    err_row = f"  {'':4s} {'ERRORS':<45s}"
    for mode in ("text", "vector", "hybrid"):
        err_row += f" {errors[mode]:>6d}"
    print(err_row)

    # ── Tabel 2: Top-1 Result per mode (EVALUASI RELEVANSI) ──
    print(f"\n{'═' * WW}")
    print(f"   TOP-1 RESULT PER MODE (apakah hasil pertama benar?)")
    print(f"{'═' * WW}\n")

    header2 = f"  {'No':<4s} {'Query':<35s} {'Text Top-1':<30s} {'Vector Top-1':<30s} {'Hybrid Top-1':<30s}"
    print(header2)
    print(f"  {'─' * (WW - 4)}")

    for idx, (query, results) in enumerate(zip(queries, all_results), 1):
        t_label = _top1_label(*results["text"])
        v_label = _top1_label(*results["vector"])
        h_label = _top1_label(*results["hybrid"])
        row = f"  {idx:<4d} {query[:33]:<35s} {t_label:<30s} {v_label:<30s} {h_label:<30s}"
        print(row)

    print(f"{'═' * WW}")


def export_to_excel(all_results, queries, collection, query_by, k, filename=None):
    """Export semua hasil pencarian ke file Excel dengan 2 sheet."""
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"search_results_{collection}_{ts}.xlsx"

    wb = Workbook()

    # ── Styles ──
    header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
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
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align
            cell.border = thin_border

    def auto_width(ws):
        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 3, 60)

    # ══════════════════════════════════════════
    # Sheet 1: Summary (ringkasan per query)
    # ══════════════════════════════════════════
    ws1 = wb.active
    ws1.title = "Summary"

    # Info header
    ws1.append([f"Typesense Search Results — {collection}"])
    ws1.merge_cells("A1:H1")
    ws1["A1"].font = Font(name="Calibri", bold=True, size=14, color="2F5496")
    ws1.append([f"Query By: {query_by}  |  Top-K: {k}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
    ws1.merge_cells("A2:H2")
    ws1.append([])

    # Table header
    summary_headers = ["No", "Query", "Text Hits", "Vector Hits", "Hybrid Hits",
                       "Text Status", "Vector Status", "Hybrid Status"]
    ws1.append(summary_headers)
    style_header(ws1, row=4)

    for idx, (query, results) in enumerate(zip(queries, all_results), 1):
        row_data = [idx, query]
        for mode in ("text", "vector", "hybrid"):
            hits, err = results[mode]
            row_data.append(len(hits) if err is None else 0)
        for mode in ("text", "vector", "hybrid"):
            _, err = results[mode]
            row_data.append("OK" if err is None else f"Error: {err}")
        ws1.append(row_data)
        r = ws1.max_row
        for c in range(1, len(row_data) + 1):
            ws1.cell(row=r, column=c).border = thin_border

    # Total row
    total_row = ws1.max_row + 1
    ws1.cell(row=total_row, column=2, value="TOTAL").font = Font(bold=True)
    for col_idx, mode in enumerate(("text", "vector", "hybrid"), 3):
        total = sum(
            len(r[mode.split()[0] if " " in mode else mode][0])
            for r in all_results if r[mode][1] is None
        )
        cell = ws1.cell(row=total_row, column=col_idx, value=total)
        cell.font = Font(bold=True)
        cell.border = thin_border

    auto_width(ws1)

    # ══════════════════════════════════════════
    # Sheet 2: Detail (setiap hit individual)
    # ══════════════════════════════════════════
    ws2 = wb.create_sheet("Detail")
    detail_headers = ["Query", "Mode", "Rank", "ID", "Content",
                      "Text Match Score", "Vector Distance", "Rank Fusion Score"]
    ws2.append(detail_headers)
    style_header(ws2, row=1)

    for query, results in zip(queries, all_results):
        for mode in ("text", "vector", "hybrid"):
            hits, err = results[mode]
            if err is not None:
                ws2.append([query, mode.upper(), "-", "-", f"Error: {err}", "-", "-", "-"])
                continue
            if not hits:
                ws2.append([query, mode.upper(), "-", "-", "Tidak ada hasil", "-", "-", "-"])
                continue
            for rank, h in enumerate(hits, 1):
                hybrid_info = h.get("hybrid_info")
                rf_score = hybrid_info.get("rank_fusion_score") if isinstance(hybrid_info, dict) else None
                content = (h.get("content") or "")[:300]
                row_data = [
                    query,
                    mode.upper(),
                    rank,
                    h.get("id", "-"),
                    content,
                    h.get("text_match_score"),
                    h.get("vector_distance"),
                    rf_score,
                ]
                ws2.append(row_data)
                r = ws2.max_row
                fill = mode_fills.get(mode)
                for c in range(1, len(row_data) + 1):
                    cell = ws2.cell(row=r, column=c)
                    cell.border = thin_border
                    if fill:
                        cell.fill = fill

    auto_width(ws2)

    wb.save(filename)
    print(f"Hasil disimpan ke: {filename}")
    return filename


if __name__ == "__main__":
    COLLECTION = "hospitals"
    QUERY_BY = "hospital,embed_text"
    K = 5
    QUERIES = [
        # ── Kategori 1: Akronim / Singkatan (Vector gagal, Hybrid bisa keyword match) ──
        "SHMK",                                  # Alias Siloam Makassar — vector tidak paham akronim; text match bisa
        "SHKJ",                                  # Alias Siloam Kebon Jeruk — sama, singkatan pendek
        "RSUSW",                                 # Alias RSU Syubbanul Wathon — sangat pendek & unik

        # ── Kategori 2: Typo / Salah Ejaan (Vector salah embed, keyword fuzzy bisa selamatkan) ──
        "Silom Hosptial Balikpapn",              # Typo ganda: Silom, Hosptial, Balikpapn
        "Siloam Sriwijya Palembagn",             # Typo: Sriwijya, Palembagn — fuzzy text match lebih toleran

        # ── Kategori 3: Gabungan Constraint Lokasi (Vector tidak bisa filter, Hybrid bisa match keyword) ──
        "Siloam yang ada di provinsi Sulawesi Tenggara",  # Constraint spesifik: provinsi exact → keyword match
        "Rumah sakit di kota Manado",            # Harus match keyword "Manado" — vector bisa salah ke kota lain
        "Rumah sakit Siloam Kalimantan Tengah",  # Constraint provinsi: Kalimantan Tengah → exact keyword penting

        # ── Kategori 4: Negasi / Pengecualian (Vector tidak memahami negasi) ──
        "Siloam di Jawa selain Jakarta",         # Negasi: selain Jakarta — vector tidak bisa exclude
        "Rumah sakit bukan Siloam yang ada di Bali",  # Negasi: bukan Siloam — vector tidak paham "bukan"

        # ── Kategori 5: Cross-Field Reasoning (butuh gabungan field) ──
        "RS Jantung Diagram Cinere",             # Alternatif_name di data; vector embed mungkin tidak punya info ini
        "RUMAH SAKIT SILOAM BANGKA",             # Hospital_2 field — keyword match exact, vector mungkin tidak ada

        # ── Kategori 6: Query Natural Language Kompleks (Vector terlalu generik) ──
        "Cari rumah sakit Siloam yang letaknya di pulau Sumatera",  # Vector: "Sumatera" ambigu; keyword: match provinsi
        "Siloam terdekat dari Bandara Ngurah Rai", # Relasi geografis implisit — vector tidak paham jarak fisik
        "Rumah sakit yang menerima pasien di kota Cirebon", # Kota spesifik — keyword match "Cirebon" lebih reliable
    ]

    print(f"{SEP}\n   TYPESENSE SEARCH COMPARISON TOOL")
    print(f"  Collection : {COLLECTION}")
    print(f"  Query By   : {QUERY_BY}")
    print(f"  Queries    : {len(QUERIES)} query")
    print(f"  Top-K      : {K}\n{SEP}")

    retriever = TypesenseRetriever(collection_name=COLLECTION, query_by=QUERY_BY, k=K)

    all_results = []

    for q_idx, query in enumerate(QUERIES, 1):
        # print(f"\n{'▓' * W}")
        print(f"  QUERY {q_idx}/{len(QUERIES)}: \"{query}\"")
        # print(f"{'▓' * W}")

        # Embed query sekali per query, dipakai untuk display di vector & hybrid
        query_emb = _embed(query)

        results = {}
        for mode in ("text", "vector", "hybrid"):
            hits, error = run_search_safe(retriever, query, mode)
            results[mode] = (hits, error)
            pretty_print_hits(mode, hits, query, error=error, query_embedding=query_emb)

        print_summary(results)
        all_results.append(results)

    # Ringkasan agregat semua query
    print_aggregate_summary(all_results, QUERIES)

    # Export ke Excel
    export_to_excel(all_results, QUERIES, COLLECTION, QUERY_BY, K)