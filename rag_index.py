import hashlib, json, os
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import ollama as lama, typesense

#  Config 
TYPESENSE_CLIENT = typesense.Client({
    "nodes": [{"host": os.getenv("TYPESENSE_HOST", "localhost"),
               "port": os.getenv("TYPESENSE_PORT", "8108"),
               "protocol": os.getenv("TYPESENSE_PROTOCOL", "http")}],
    "api_key": os.getenv("TYPESENSE_API_KEY"),
    "connection_timeout_seconds": 10,
})

OLLAMA_CLIENT = lama.Client(
    host=os.getenv("OLLAMA_HOST", "https://boats-billing-kinds-detected.trycloudflare.com")
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "hf.co/rizkysulaeman/Embedding-Gemma-300m-Healthcare:F16"
)


def _embed(text: str) -> List[float]:
    return OLLAMA_CLIENT.embeddings(model=EMBEDDING_MODEL, prompt=text)["embedding"]


def _content_hash(text: str) -> str:
    """Menghasilkan hash SHA-256 dari embed_text untuk deteksi perubahan konten."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#  Embed-text builders (hanya field semantik tinggi) ─
def _hospital_text(r: Mapping[str, Any]) -> str:
    parts = [f"Rumah Sakit: {r['Hospital']}"]
    for k, lbl in [("Hospital_2", "Nama lain"), ("Alternatif_name", "Nama alternatif"), ("Alias", "Alias")]:
        if r.get(k): parts.append(f"{lbl}: {r[k]}")
    loc = ", ".join(filter(None, [
        f"Kecamatan {r['District']}" if r.get("District") else "",
        f"Kota {r['City']}" if r.get("City") else "",
        f"Provinsi {r['Province']}" if r.get("Province") else "",
    ]))
    if loc: parts.append(f"Lokasi: {loc}")
    return ". ".join(parts)


def _faq_text(r: Mapping[str, Any]) -> str:
    return f"Pertanyaan: {r.get('prompt', '')}. Jawaban: {r.get('completion', '')}"


def _doctor_text(r: Mapping[str, Any]) -> str:
    parts = []
    for k, lbl in [("name", "Dokter"), ("specialization_name", "Spesialisasi"),
                    ("sub_specialization_name", "Sub-spesialisasi")]:
        if r.get(k): parts.append(f"{lbl}: {r[k]}")
    names = [h["hospital_name"] for h in (r.get("hospital_ids") or []) if h.get("hospital_name")]
    if names: parts.append(f"Praktik di: {', '.join(names)}")
    return ". ".join(parts)


#  Stable ID generators ─
def _hospital_id(rec: Mapping[str, Any], idx: int) -> str:
    """Hospital menggunakan field 'No' sebagai ID stabil."""
    return str(rec["No"])


def _faq_id(rec: Mapping[str, Any], idx: int) -> str:
    """FAQ tidak punya ID alami, gunakan hash prompt sebagai ID stabil."""
    return hashlib.md5(rec.get("prompt", "").encode("utf-8")).hexdigest()[:16]


def _doctor_id(rec: Mapping[str, Any], idx: int) -> str:
    """Doctor menggunakan doctor_id sebagai ID stabil."""
    return str(rec.get("doctor_id", idx))


#  Doc builders (sesuai schema collection.py) 
def _hospital_doc(rec: Mapping[str, Any], idx: int) -> dict:
    doc = {"id": _hospital_id(rec, idx), "no": rec["No"], "hospital_id": rec["Id"],
           "hospital": rec["Hospital"], "alias": rec.get("Alias", ""),
           "address": rec.get("Address", ""), "district": rec.get("District", ""),
           "city": rec.get("City", ""), "province": rec.get("Province", ""),
           "slug": rec.get("Slug", ""), "lng": rec.get("lng"), "lat": rec.get("lat")}
    if rec.get("Hospital_2"): doc["hospital_2"] = rec["Hospital_2"]
    return doc


def _faq_doc(rec: Mapping[str, Any], idx: int) -> dict:
    return {"id": _faq_id(rec, idx), "prompt": rec.get("prompt", ""), "completion": rec.get("completion", "")}


def _doctor_doc(rec: Mapping[str, Any], idx: int) -> dict:
    hospitals = rec.get("hospital_ids") or []
    doc = {
        "id": _doctor_id(rec, idx), "doctor_id": rec.get("doctor_id", ""), "name": rec.get("name", ""),
        "specialization_name": rec.get("specialization_name") or "",
        "specialization_name_en": rec.get("specialization_name_en") or "",
        "sub_specialization_name": rec.get("sub_specialization_name") or "",
        "sub_specialization_name_en": rec.get("sub_specialization_name_en") or "",
        "image_url": rec.get("image_url") or "",
        "is_emergency_enable": rec.get("is_emergency_enable", False),
        "consultation_price": rec.get("consultation_price") or 0,
        "teleconsult_price": rec.get("teleconsult_price") or 0,
        "is_have_schedule": rec.get("is_have_schedule", False),
        "consultation_type": rec.get("consultation_type") or "",
        "doctor_seo_key": rec.get("doctor_seo_key") or "",
        "next_avail": rec.get("next_avail") or "",
        "hospital_names": [h["hospital_name"] for h in hospitals if h.get("hospital_name")],
        "hospital_aliases": [h["alias"] for h in hospitals if h.get("alias")],
    }
    for k in ("doctor_hope_id", "gender_name", "specialization_id"):
        if rec.get(k) is not None: doc[k] = rec[k]
    return doc


#  Schemas ─
def _f(name, typ, optional=False):
    d = {"name": name, "type": typ}
    if optional: d["optional"] = True
    return d

_HOSPITAL_SCHEMA = [
    _f("id","string"), _f("no","int32"), _f("hospital_id","string"), _f("hospital","string"),
    _f("hospital_2","string",True), _f("alias","string"), _f("address","string"),
    _f("district","string"), _f("city","string"), _f("province","string"),
    _f("slug","string",True), _f("lng","float",True), _f("lat","float",True),
]

_FAQ_SCHEMA = [_f("id","string"), _f("prompt","string"), _f("completion","string")]

_DOCTOR_SCHEMA = [
    _f("id","string"), _f("doctor_id","string"), _f("name","string"),
    _f("doctor_hope_id","int64",True), _f("gender_name","string",True),
    _f("specialization_id","string",True), _f("specialization_name","string",True),
    _f("specialization_name_en","string",True), _f("sub_specialization_name","string",True),
    _f("sub_specialization_name_en","string",True), _f("image_url","string",True),
    _f("is_emergency_enable","bool",True), _f("consultation_price","int64",True),
    _f("teleconsult_price","int64",True), _f("is_have_schedule","bool",True),
    _f("consultation_type","string",True), _f("doctor_seo_key","string",True),
    _f("next_avail","string",True), _f("hospital_names","string[]",True),
    _f("hospital_aliases","string[]",True),
]

# Registry: collection → (text_builder, doc_builder, schema, label_field)
DATASET_REGISTRY = {
    "hospitals": (_hospital_text, _hospital_doc, _HOSPITAL_SCHEMA, "Hospital"),
    "faqs":      (_faq_text,      _faq_doc,      _FAQ_SCHEMA,      "prompt"),
    "doctors":   (_doctor_text,   _doctor_doc,    _DOCTOR_SCHEMA,   "name"),
}


#  Helper: ambil content_hash existings dari Typesense ─
def _fetch_existing_hashes(collection_name: str) -> Dict[str, str]:
    """
    Mengambil semua document ID beserta content_hash dari collection yang sudah ada.
    Return dict {id: content_hash}.
    """
    try:
        # Cek apakah collection ada
        info = TYPESENSE_CLIENT.collections[collection_name].retrieve()
    except typesense.exceptions.ObjectNotFound:
        return {}

    # Cek apakah field content_hash ada di schema
    field_names = [f["name"] for f in info.get("fields", [])]
    if "content_hash" not in field_names:
        return {}

    existing: Dict[str, str] = {}
    num_docs = info.get("num_documents", 0)

    if num_docs == 0:
        return {}

    # Gunakan search dengan pagination untuk fetch semua id + content_hash
    page = 1
    per_page = 250
    while True:
        results = TYPESENSE_CLIENT.collections[collection_name].documents.search({
            "q": "*",
            "per_page": per_page,
            "page": page,
            "include_fields": "id,content_hash",
        })
        hits = results.get("hits", [])
        if not hits:
            break
        for hit in hits:
            doc = hit["document"]
            existing[doc["id"]] = doc.get("content_hash", "")
        if len(hits) < per_page:
            break
        page += 1

    return existing


#  Core: ensure collection + index 
def ensure_collection(name: str) -> str:
    existing_collections = [c["name"] for c in TYPESENSE_CLIENT.collections.retrieve()]
    if name in existing_collections:
        # Pastikan field content_hash, embed_text, vector ada (backward compatibility)
        _ensure_content_hash_field(name)
        _ensure_embedding_fields(name)
        return name
    num_dim = len(_embed("sample"))
    fields = list(DATASET_REGISTRY[name][2]) + [
        {"name": "embed_text", "type": "string", "optional": True},
        {"name": "content_hash", "type": "string", "optional": True},
        {"name": "vector", "type": "float[]", "num_dim": num_dim},
    ]
    TYPESENSE_CLIENT.collections.create({"name": name, "fields": fields})
    print(f"Collection '{name}' dibuat ({num_dim} dimensi).")
    return name


def _ensure_embedding_fields(collection_name: str):
    """Tambahkan field embed_text dan vector ke collection yang sudah ada jika belum ada."""
    info = TYPESENSE_CLIENT.collections[collection_name].retrieve()
    field_names = [f["name"] for f in info.get("fields", [])]
    fields_to_add = []

    if "embed_text" not in field_names:
        fields_to_add.append({"name": "embed_text", "type": "string", "optional": True})

    if "vector" not in field_names:
        num_dim = len(_embed("sample"))
        fields_to_add.append({"name": "vector", "type": "float[]", "num_dim": num_dim})

    if fields_to_add:
        TYPESENSE_CLIENT.collections[collection_name].update({"fields": fields_to_add})
        added = ", ".join(f["name"] for f in fields_to_add)
        print(f"  Field '{added}' ditambahkan ke collection '{collection_name}'.")


def _ensure_content_hash_field(collection_name: str):
    """Tambahkan field content_hash ke collection yang sudah ada jika belum ada."""
    info = TYPESENSE_CLIENT.collections[collection_name].retrieve()
    field_names = [f["name"] for f in info.get("fields", [])]
    if "content_hash" not in field_names:
        TYPESENSE_CLIENT.collections[collection_name].update({
            "fields": [{"name": "content_hash", "type": "string", "optional": True}]
        })
        print(f"  Field 'content_hash' ditambahkan ke collection '{collection_name}'.")


def index_records(records: List[Mapping[str, Any]], collection_name: str,
                  batch_size: int = 128, force: bool = False):
    """
    Index records ke Typesense dengan incremental embedding.

    Args:
        records:         List data mentah dari file.
        collection_name: Nama collection Typesense.
        batch_size:      Ukuran batch untuk upsert.
        force:           Jika True, embed ulang semua record (abaikan cache hash).
    """
    col = ensure_collection(collection_name)
    text_fn, doc_fn, _, label_field = DATASET_REGISTRY[collection_name]
    total = len(records)

    #  Step 0: Deduplikasi per ID (simpan versi terakhir) 
    # Jika file memiliki record duplikat (ID sama, konten berbeda),
    # hanya versi terakhir yang diproses agar tidak terjadi siklus
    # re-embedding berulang.
    record_map: Dict[str, Tuple[int, Mapping[str, Any], dict]] = {}
    for i, rec in enumerate(records, 1):
        doc = doc_fn(rec, i)
        record_map[doc["id"]] = (i, rec, doc)

    duplicates = total - len(record_map)
    if duplicates > 0:
        print(f"Ditemukan {duplicates} record duplikat (ID sama) — "
              f"hanya versi terakhir per ID yang diproses.")

    #  Step 1: Ambil hash yang sudah ada di Typesense 
    if not force:
        print(f"  Mengambil data existing dari '{col}'...")
        existing_hashes = _fetch_existing_hashes(collection_name)
        print(f"  Ditemukan {len(existing_hashes)} dokumen existing.")
    else:
        existing_hashes = {}
        print("  Mode force: semua record akan di-embed ulang.")

    #  Step 2: Filter — hanya embed record baru / berubah 
    docs_to_upsert = []
    skipped = 0
    total_unique = len(record_map)

    for doc_id, (i, rec, doc) in record_map.items():
        txt = text_fn(rec)
        new_hash = _content_hash(txt)

        # Cek apakah embed_text content sama dengan yang sudah ada
        old_hash = existing_hashes.get(doc_id)
        if old_hash and old_hash == new_hash and not force:
            skipped += 1
            continue

        # Record baru atau berubah → perlu embedding
        label = str(rec.get(label_field, doc_id))
        status = "BARU" if doc_id not in existing_hashes else "UPDATE"
        print(f"  [{i}/{total}] [{status}] Embedding: {label}")

        doc["embed_text"] = txt
        doc["content_hash"] = new_hash
        doc["vector"] = _embed(txt)
        docs_to_upsert.append(doc)

    #  Step 3: Laporan filtering ─
    print(f"\n  Ringkasan:")
    print(f"     Total record dari file  : {total}")
    if duplicates > 0:
        print(f"     Record duplikat (skip)  : {duplicates}")
    print(f"     Record unik             : {total_unique}")
    print(f"     Sudah ada (skip)        : {skipped}")
    print(f"     Perlu embed (baru/ubah) : {len(docs_to_upsert)}")

    if not docs_to_upsert:
        print("  Tidak ada data baru untuk di-index. Semua sudah up-to-date!")
        return

    #  Step 4: Batch upsert 
    print(f"\n  Mengirim {len(docs_to_upsert)} dokumen ke Typesense...")
    for i in range(0, len(docs_to_upsert), batch_size):
        batch = docs_to_upsert[i:i+batch_size]
        results = TYPESENSE_CLIENT.collections[col].documents.import_(batch, {"action": "upsert"})
        ok = sum(1 for r in results if r.get("success"))
        fail = len(batch) - ok
        print(f"  Batch {i//batch_size+1}: {ok} ok, {fail} gagal.")
        if fail:
            for r in results:
                if not r.get("success"):
                    print(f"    ❌ Error: {r}")

    print(f"  ✅ Total {len(docs_to_upsert)} record baru/update di-index ke '{col}'.")


#  Load & index from file 
def _load_file(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        first = f.read(1)
    if first == "[":
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def index_from_file(path: str, collection_name: str, force: bool = False):
    """
    Index data dari file ke Typesense secara inkremental.

    Args:
        path:            Path ke file JSON/JSONL.
        collection_name: Nama collection Typesense.
        force:           Jika True, hapus collection lama dan embed ulang semua.
    """
    records = _load_file(path)
    print(f"Membaca {len(records)} record dari '{path}'.")

    if force:
        # Mode force: hapus collection lama dan buat ulang
        try:
            TYPESENSE_CLIENT.collections[collection_name].delete()
            print(f"Collection '{collection_name}' lama dihapus (mode force).")
        except Exception as e:
            print(f"Info: {e} (collection mungkin belum ada)")

    index_records(records, collection_name, force=force)


#  Entry point ─
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Incremental embedding & indexing ke Typesense."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Hapus collection lama dan embed ulang semua dari awal."
    )
    parser.add_argument(
        "--collections", nargs="*", default=None,
        help="Nama collection yang ingin di-index (default: semua). "
             "Contoh: --collections doctors faqs"
    )
    args = parser.parse_args()

    datasets = [
        (os.getenv("HOSPITAL_DATA", "hospitals_prod.json"), "hospitals"),
        (os.getenv("FAQ_DATA", "faqs_extend_no_split.jsonl"), "faqs"),
        (os.getenv("DOCTOR_DATA", "doctors.json"), "doctors"),
    ]

    # Filter dataset jika --collections ditentukan
    if args.collections:
        datasets = [(p, c) for p, c in datasets if c in args.collections]
        if not datasets:
            print(f"❌ Collection '{args.collections}' tidak ditemukan di registry.")
            exit(1)

    print(f"Model embedding: {EMBEDDING_MODEL}")
    print(f"Mode: {'FORCE (embed ulang semua)' if args.force else 'INCREMENTAL (hanya data baru/berubah)'}\n")

    for path, col in datasets:
        print(f"{'='*60}\nDataset : {path}\nCollection: {col}\n{'='*60}")
        index_from_file(path, col, force=args.force)
        print()

    print("=== Selesai! Semua dataset berhasil diproses. ===")
