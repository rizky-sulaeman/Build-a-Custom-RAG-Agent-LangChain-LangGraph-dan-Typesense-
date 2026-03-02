# ── Mock Data (Stub) ──────────────────────────────────────────────
# Tiap agent punya dataset kecil untuk menjawab pertanyaan dummy.
# Di production, data ini diganti oleh Typesense retrieval (lihat custom_rag.py).

"""
Data dummy untuk evaluasi retrieval. Tiga collection: hospitals (embedded), faqs (text-only), doctors (text-only).
- MOCK_FAQ_DATA: Pertanyaan umum tentang layanan rumah sakit.
- MOCK_DOCTOR_DATA: Informasi tentang dokter, spesialisasi, dan rumah sakit tempat mereka praktek.
- MOCK_HOSPITAL_DATA: Detail tentang rumah sakit, termasuk alamat dan kota.
"""

MOCK_FAQ_DATA = [
    {"id": "1", "prompt": "Apa itu BPJS?", "completion": "BPJS adalah Badan Penyelenggara Jaminan Sosial, program pemerintah untuk jaminan kesehatan nasional.", "confidence": 0.95},
    {"id": "2", "prompt": "Bagaimana cara daftar rawat jalan?", "completion": "Pendaftaran rawat jalan bisa dilakukan melalui aplikasi MySiloam atau datang langsung ke counter pendaftaran rumah sakit.", "confidence": 0.90},
    {"id": "3", "prompt": "Apakah bisa konsultasi online?", "completion": "Ya, Siloam menyediakan layanan telekonsultasi melalui aplikasi MySiloam untuk konsultasi dokter secara online.", "confidence": 0.88},
    {"id": "4", "prompt": "Berapa biaya rawat inap?", "completion": "Biaya rawat inap bervariasi tergantung kelas kamar dan jenis perawatan. Silakan hubungi bagian admisi untuk estimasi biaya.", "confidence": 0.85},
    {"id": "5", "prompt": "Jam operasional rumah sakit?", "completion": "Rumah sakit Siloam beroperasi 24 jam untuk unit gawat darurat. Poliklinik buka Senin-Sabtu pukul 07.00-21.00.", "confidence": 0.92},
]

MOCK_DOCTOR_DATA = [
    {"id": "1", "name": "dr. Andi Wijaya, Sp.PD", "specialization": "Penyakit Dalam", "hospital": "Siloam Hospitals Kebon Jeruk", "confidence": 0.93},
    {"id": "2", "name": "dr. Siti Rahmawati, Sp.A", "specialization": "Anak", "hospital": "Siloam Hospitals Lippo Village", "confidence": 0.91},
    {"id": "3", "name": "dr. Budi Santoso, Sp.OG", "specialization": "Obstetri dan Ginekologi", "hospital": "Siloam Hospitals TB Simatupang", "confidence": 0.89},
    {"id": "4", "name": "dr. Maya Kusuma, Sp.JP", "specialization": "Jantung dan Pembuluh Darah", "hospital": "Siloam Hospitals Semanggi", "confidence": 0.94},
    {"id": "5", "name": "dr. Reza Pratama, Sp.B", "specialization": "Bedah Umum", "hospital": "Siloam Hospitals Kebon Jeruk", "confidence": 0.87},
]

MOCK_HOSPITAL_DATA = [
    {"id": "1", "hospital": "Siloam Hospitals Kebon Jeruk", "alias": "SHKJ", "address": "Jl. Raya Perjuangan No.Kav. 8", "city": "Jakarta Barat", "province": "DKI Jakarta", "confidence": 0.96},
    {"id": "2", "hospital": "Siloam Hospitals Lippo Village", "alias": "SHLV", "address": "Jl. Siloam No.6, Lippo Karawaci", "city": "Tangerang", "province": "Banten", "confidence": 0.95},
    {"id": "3", "hospital": "Siloam Hospitals TB Simatupang", "alias": "SHTBS", "address": "Jl. R.A. Kartini No.8", "city": "Jakarta Selatan", "province": "DKI Jakarta", "confidence": 0.90},
    {"id": "4", "hospital": "Siloam Hospitals Semanggi", "alias": "SHSM", "address": "Jl. Garnisun Dalam No.2-3", "city": "Jakarta Selatan", "province": "DKI Jakarta", "confidence": 0.88},
    {"id": "5", "hospital": "Siloam Hospitals Yogyakarta", "alias": "SHYK", "address": "Jl. Laksda Adisucipto No.32-34", "city": "Yogyakarta", "province": "DI Yogyakarta", "confidence": 0.92},
]
