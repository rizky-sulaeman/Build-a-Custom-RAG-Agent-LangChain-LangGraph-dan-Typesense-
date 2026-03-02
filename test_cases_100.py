"""
Test Cases per Collection untuk Evaluasi Retriever
Format: list of query strings
"""


# HOSPITAL_CASES — 100 test queries

HOSPITAL_CASES = [
    #  Exact Name Match 
    "Siloam Hospitals Denpasar",
    "BIMC Kuta",
    "BIMC Nusa Dua",
    "MRCCC Siloam Hospitals Semanggi",
    "Siloam Heart Hospital",
    "RSU Syubbanul Wathon",
    "Siloam Hospitals Balikpapan",
    "Siloam Hospitals Kebon Jeruk",
    "Siloam Hospitals Lippo Village",
    "Siloam Hospitals Surabaya",
    "Siloam Hospitals Yogyakarta",
    "Siloam Hospitals Semarang",
    "Siloam Hospitals Medan",
    "Siloam Hospitals Makassar",
    "Siloam Hospitals Manado",
    #  Alias / Singkatan 
    "MRCCC",
    "SHBP",
    "SHMK",
    "SHKJ",
    "RSUSW",
    "SHDP",
    "SHYG",
    "SHLV",
    "SHBB",
    "SHAB",
    #  Lokasi / Wilayah 
    "Rumah sakit di Bali",
    "Rumah sakit di Jakarta Selatan",
    "Rumah sakit di Kalimantan",
    "Siloam di Sulawesi",
    "Siloam di Bekasi",
    "Rumah sakit di Jawa Barat",
    "Rumah sakit di DKI Jakarta",
    "Siloam di Sumatera",
    "Rumah sakit di Banten",
    "Siloam di Nusa Tenggara",
    "Rumah sakit di kota Manado",
    "Rumah sakit di Tangerang",
    "Rumah sakit Siloam Kalimantan Tengah",
    "Siloam di provinsi Sulawesi Tenggara",
    "Rumah sakit di kota Depok",
    #  Semantik / Natural Language 
    "Cari rumah sakit Siloam di pulau Sumatera",
    "Siloam terdekat dari Bandara Ngurah Rai",
    "Rumah sakit yang menerima pasien di Cirebon",
    "RS Siloam di pulau Jawa",
    "Rumah sakit Siloam yang ada di Maluku",
    "RS di Indonesia bagian timur",
    "Siloam paling timur di Indonesia",
    "Rumah sakit dekat Lippo Karawaci",
    "RS Siloam cabang Palembang",
    "Siloam di kota Bogor",
    #  Typo / Salah Ejaan 
    "Silom Hosptal Yogyakarta",
    "Siloam Sriwijya Palembagn",
    "Silom Hosptial Balikpapn",
    "Siloam Hospitas Jember",
    "Siloam Hosptials Kupang",
    #  Nama Alternatif 
    "Rumah Sakit Putera Bahagia",
    "RS Jantung Diagram Cinere",
    "Siloam Palembang",
    "RUMAH SAKIT SILOAM BANGKA",
    "Siloam Hospitals Dhirga Surya Medan",
    #  Negasi / Pengecualian 
    "Siloam di Jawa selain Jakarta",
    "Rumah sakit bukan Siloam yang ada di Bali",
    #  Cross-field 
    "Siloam Hospitals Bangka Belitung",
    "Siloam di Kepulauan Bangka Belitung",
    "Siloam Hospitals Purwakarta",
    "Siloam Hospitals Bogor",
    "Siloam Hospitals Jambi",
    "Siloam Hospitals Jember",
    "Siloam Hospitals Mataram",
    "Siloam Hospitals Kupang",
    #  Kota spesifik 
    "Rumah sakit di Balikpapan",
    "Rumah sakit di Banjarmasin",
    "Rumah sakit di Palangka Raya",
    "RS di Ambon",
    "Rumah sakit di Makassar",
    "RS di Surabaya",
    "Rumah sakit di Semarang",
    "RS di Medan",
    "Rumah sakit di Jambi",
    "RS di Kupang",
    #  Gabungan Constraint 
    "Siloam di Jakarta yang bukan Kebon Jeruk",
    "Siloam di Jawa Timur",
    "Siloam di Sulawesi Selatan",
    "Siloam di Sulawesi Utara",
    "Siloam di Sumatera Selatan",
    #  Pertanyaan natural 
    "Dimana Siloam terdekat dari Yogyakarta?",
    "Saya cari RS Siloam di Bau-Bau",
    "RS Siloam yang ada di Labuan Bajo",
    "Klinik Siloam di SOE",
    "Siloam cabang Lippo Cikarang",
    #  Variasi query 
    "Siloam Hospitals Kelapa Dua Tangerang",
    "Siloam Hospitals ASRI Jakarta",
    "Siloam Agora Cempaka Putih",
    "Siloam Hospitals Ambon Maluku",
    "Siloam Mampang Jakarta Selatan",
    "Siloam TB Simatupang",
    "Siloam Sentosa Bekasi",
    "SILOAM CLINIC SOE",
    "Siloam Paal Dua Manado",
    "Siloam Lubuk Linggau",
]


# FAQ_CASES — 50 test queries

FAQ_CASES = [
    #  Exact Question Match 
    "Di mana ada lokasi Rumah Sakit Siloam?",
    "Apa jenis kamar rawat inap yang tersedia?",
    "Apa standar keamanan suplai darah yang diambil di rumah sakit?",
    #  Paraphrased Questions 
    "Dimana letak RS Siloam?",
    "Kamar apa saja yang ada untuk rawat inap?",
    "Bagaimana standar keamanan darah di RS?",
    #  Keyword-based Queries 
    "lokasi rumah sakit",
    "kamar rawat inap",
    "suplai darah palang merah",
    "Siloam cabang",
    #  Medical Services 
    "layanan IGD",
    "radiologi dan laboratorium",
    "prosedur check up kesehatan",
    "cara daftar online",
    "biaya konsultasi dokter",
    #  Insurance & Payment 
    "apakah menerima BPJS?",
    "cara klaim asuransi",
    "metode pembayaran yang diterima",
    "cicilan biaya rumah sakit",
    "kartu kredit bisa tidak?",
    #  Appointment & Schedule 
    "cara buat janji dengan dokter",
    "jam buka rumah sakit",
    "jadwal dokter spesialis",
    "batal janji temu dokter",
    "reschedule appointment",
    #  Facilities 
    "fasilitas parkir",
    "ada musholla tidak?",
    "kantin rumah sakit",
    "wifi gratis pasien",
    "ruang tunggu keluarga",
    #  Emergency Services 
    "nomor telepon darurat",
    "ambulance 24 jam",
    "prosedur pasien gawat darurat",
    "UGD buka 24 jam?",
    "emergency cardiac care",
    #  Maternity & Child Care 
    "paket melahirkan",
    "NICU untuk bayi prematur",
    "dokter spesialis anak",
    "imunisasi bayi",
    "kelas hamil ibu",
    #  Specialized Services 
    "bedah jantung",
    "kemoterapi kanker",
    "fisioterapi",
    "cuci darah hemodialisis",
    "transplantasi organ",
    #  General Health Questions 
    "cara menjaga kesehatan jantung",
    "gejala diabetes",
    "pencegahan stroke",
    "makanan sehat untuk jantung",
    "pentingnya medical check up rutin",
]


# DOCTOR_CASES — 50 test queries

DOCTOR_CASES = [
    #  Exact Doctor Name 
    "Prof. Dr. Abdus Syukur, SpB-KBD",
    "Prof. Dr. Ali Ghanie, SpPD-KKV",
    "Prof. dr. Chaidir Arif Mochtar, SpU (K), PhD",
    "Prof. Dr. dr. Aru W. Sudoyo, SpPD-KHOM, FINASIM",
    #  Partial Name Match 
    "Dr. Abdus Syukur",
    "Ali Ghanie",
    "Chaidir Arif",
    "Aru Sudoyo",
    #  Specialization Search 
    "dokter bedah digestif",
    "dokter spesialis kardiovaskular",
    "dokter urologi onkologi",
    "dokter onkologi kanker",
    "spesialis penyakit dalam",
    "dokter jantung",
    "dokter anak",
    #  Hospital Location 
    "dokter di Siloam Surabaya",
    "dokter di Siloam Palembang",
    "dokter di Siloam ASRI",
    "dokter di Jakarta",
    "dokter di Surabaya",
    #  Combined Constraints 
    "dokter bedah di Surabaya",
    "dokter jantung di Palembang",
    "dokter urologi di Jakarta",
    "dokter kanker di Jakarta",
    "spesialis anak di Bali",
    #  Natural Language Queries 
    "Saya cari dokter bedah digestif yang bagus",
    "Dokter untuk periksa jantung",
    "Dokter spesialis untuk kanker",
    "Siapa dokter urologi terbaik?",
    "Rekomendasi dokter penyakit dalam",
    #  Specialization Keywords 
    "subspecialist surgeon",
    "cardiovascular care",
    "oncologist",
    "internal medicine",
    "pediatrician",
    #  Teleconsultation 
    "dokter yang bisa teleconsult",
    "konsultasi online dengan dokter",
    "dokter tersedia video call",
    #  Emergency Services 
    "dokter yang bisa emergency",
    "dokter IGD 24 jam",
    #  Price-related 
    "biaya konsultasi dokter spesialis",
    "harga teleconsult",
    #  Availability 
    "dokter yang ada jadwal",
    "dokter available besok",
    "jadwal praktek dokter bedah",
    #  Specific Medical Conditions 
    "dokter untuk penyakit jantung koroner",
    "dokter untuk batu ginjal",
    "dokter untuk kemoterapi",
    "dokter untuk operasi tumor",
    "dokter untuk hipertensi",
]
