"""
Test Cases untuk Evaluasi Retrieval System
50 test cases per collection: hospitals, faqs, doctors
Format: (query_id, query_text, {doc_id: relevance_score})
Relevance Score: 2 = highly relevant, 1 = relevant, 0 = somewhat relevant
"""


# HOSPITAL_CASES — 50 test cases

HOSPITAL_CASES = [
    #  Exact Name Match 
    ("h01", "Siloam Hospitals Denpasar", {"17": 2}),
    ("h02", "BIMC Kuta", {"1": 2}),
    ("h03", "MRCCC Siloam Hospitals Semanggi", {"3": 2}),
    ("h04", "Siloam Heart Hospital", {"4": 2}),
    ("h05", "Siloam Hospitals Balikpapan", {"10": 2}),
    ("h06", "Siloam Hospitals Kebon Jeruk", {"20": 2}),
    ("h07", "Siloam Hospitals Surabaya", {"38": 2}),
    ("h08", "Siloam Hospitals Yogyakarta", {"40": 2}),
    ("h09", "Siloam Hospitals Medan", {"31": 2}),
    ("h10", "Siloam Hospitals Makassar", {"27": 2}),
    
    #  Alias / Singkatan 
    ("h11", "MRCCC", {"3": 2}),
    ("h12", "SHBP", {"10": 2}),
    ("h13", "SHMK", {"27": 2}),
    ("h14", "SHKJ", {"20": 2}),
    ("h15", "SHYG", {"40": 2}),
    
    #  Lokasi / Wilayah 
    ("h16", "Rumah sakit di Bali", {"1": 1, "2": 1, "17": 1}),
    ("h17", "Rumah sakit di Jakarta Selatan", {"3": 1, "9": 1, "28": 1, "39": 1}),
    ("h18", "Rumah sakit di Kalimantan", {"10": 1, "12": 1, "33": 1}),
    ("h19", "Siloam di Sulawesi", {"16": 1, "27": 1, "29": 1, "32": 1}),
    ("h20", "Siloam di Bekasi", {"13": 1, "14": 1, "37": 1}),
    ("h21", "Rumah sakit di Jawa Barat", {"4": 1, "13": 1, "14": 1, "15": 1, "24": 1, "34": 1, "35": 1}),
    ("h22", "Siloam di Sumatera", {"18": 1, "26": 1, "31": 1, "41": 1}),
    ("h23", "Rumah sakit di kota Manado", {"29": 1, "32": 1}),
    ("h24", "Rumah sakit di Tangerang", {"21": 1, "25": 1}),
    ("h25", "Siloam di provinsi Sulawesi Tenggara", {"16": 1}),
    
    #  Semantik / Natural Language 
    ("h26", "Cari rumah sakit Siloam di pulau Sumatera", {"18": 1, "26": 1, "31": 1, "41": 1}),
    ("h27", "Siloam terdekat dari Bandara Ngurah Rai", {"1": 1, "2": 1, "17": 1}),
    ("h28", "Rumah sakit yang menerima pasien di Cirebon", {"35": 1}),
    ("h29", "RS Siloam di pulau Jawa", {"5": 1, "13": 1, "14": 1, "15": 1, "19": 1, "34": 1, "35": 1, "36": 1, "38": 1, "40": 1}),
    ("h30", "Siloam paling timur di Indonesia", {"8": 1}),
    
    #  Typo / Salah Ejaan 
    ("h31", "Silom Hosptal Yogyakarta", {"40": 2}),
    ("h32", "Siloam Sriwijya Palembagn", {"41": 2}),
    ("h33", "Silom Hosptial Balikpapn", {"10": 2}),
    ("h34", "Siloam Hospitas Jember", {"19": 2}),
    
    #  Nama Alternatif 
    ("h35", "Rumah Sakit Putera Bahagia", {"35": 2}),
    ("h36", "RS Jantung Diagram Cinere", {"4": 2}),
    ("h37", "Siloam Palembang", {"41": 2}),
    ("h38", "RUMAH SAKIT SILOAM BANGKA", {"11": 2}),
    
    #  Kota Spesifik 
    ("h39", "Rumah sakit di Balikpapan", {"10": 1}),
    ("h40", "Rumah sakit di Banjarmasin", {"12": 1}),
    ("h41", "RS di Ambon", {"8": 1}),
    ("h42", "Rumah sakit di Makassar", {"27": 1}),
    ("h43", "RS di Surabaya", {"38": 1}),
    ("h44", "Rumah sakit di Semarang", {"36": 1}),
    ("h45", "RS di Medan", {"31": 1}),
    
    #  Gabungan Constraint 
    ("h46", "Siloam di Jakarta yang bukan Kebon Jeruk", {"3": 1, "7": 1, "9": 1, "28": 1, "39": 1}),
    ("h47", "Siloam di Jawa Timur", {"19": 1, "38": 1}),
    ("h48", "Siloam di Sulawesi Selatan", {"27": 1}),
    ("h49", "Dimana Siloam terdekat dari Yogyakarta?", {"40": 1}),
    ("h50", "Siloam cabang Lippo Cikarang", {"24": 1}),
]


# FAQ_CASES — 50 test cases




# Mapping untuk ID FAQ (untuk sampling, karena ID sebenarnya adalah hash MD5)
# Ini adalah contoh ID dari data yang sudah di-index
FAQ_ID_SAMPLES = {
    "0da0c8f9cd9f9542": "Di mana ada lokasi Rumah Sakit Siloam?",
    "d39edafab09d0c88": "Apa jenis kamar rawat inap yang tersedia?",
    "a4c8e2dae6dc1c60": "Apa standar keamanan suplai darah yang diambil di rumah sakit?",
}

# Mapping untuk ID Doctor (doctor_id dari data JSON)
DOCTOR_ID_SAMPLES = {
    "09e87f49-ce8d-4ad7-8bac-f6b08c8eb8f0": "Prof. Dr. Abdus Syukur, SpB-KBD",
    "7cb79fb6-6107-4b25-ab8f-9f9fcd727a1e": "Prof. Dr. Ali Ghanie, SpPD-KKV",
    "5502e02c-112f-4429-87cc-28e456914e2b": "Prof. dr. Chaidir Arif Mochtar, SpU (K), PhD",
    "d7d79a9a-368b-4744-8336-822f2ac2cdbd": "Prof. Dr. dr. Aru W. Sudoyo, SpPD-KHOM, FINASIM",
}


if __name__ == "__main__":
    print(f"Test Cases Summary:")
    print(f"HOSPITAL_CASES: {len(HOSPITAL_CASES)} cases")
    print(f"FAQ_CASES:      {len(FAQ_CASES)} cases")
    print(f"DOCTOR_CASES:   {len(DOCTOR_CASES)} cases")
    print(f"TOTAL:          {len(HOSPITAL_CASES) + len(FAQ_CASES) + len(DOCTOR_CASES)} cases")
