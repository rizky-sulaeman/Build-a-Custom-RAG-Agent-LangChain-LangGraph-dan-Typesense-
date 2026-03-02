
import json  # Untuk parsing dan serialisasi data dokumen
import os  # Untuk akses environment variable
from typing import List, Dict, Any, Literal 
import ollama as lama  # Client untuk model embedding
import typesense  # Client untuk Typesense search engine



# Mode pencarian retriever
SearchMode = Literal["text", "vector", "hybrid"]

# Inisialisasi client Typesense, konfigurasi dari environment variable
TYPESENSE_CLIENT = typesense.Client(
    {
        "nodes": [
            {
                "host": os.getenv("TYPESENSE_HOST", "localhost"),  # Default ke localhost
                "port": os.getenv("TYPESENSE_PORT", "8108"),  # Port default Typesense
                "protocol": os.getenv("TYPESENSE_PROTOCOL", "http"),
            }
        ],
        "api_key": os.getenv("TYPESENSE_API_KEY"),  # Wajib di-set agar bisa akses
        "connection_timeout_seconds": 10,  # Timeout koneksi
    }
)


# Client untuk OLLAMA, default host bisa diganti via env
OLLAMA_CLIENT = lama.Client(
    host=os.getenv(
        "OLLAMA_HOST",
        "https://boats-billing-kinds-detected.trycloudflare.com", # Endpoint OLLAMA default, bisa diganti dengan env
    )
)



# Nama model embedding yang dipakai
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "hf.co/rizkysulaeman/Embedding-Gemma-300m-Healthcare:F16",
)



# Fungsi untuk generate embedding dari teks pakai OLLAMA
def _embed(text: str) -> List[float]:
    rspn = OLLAMA_CLIENT.embeddings(
        model=EMBEDDING_MODEL,
        prompt=text,
    )
    return rspn["embedding"]  # Ambil vektor embedding saja


# Retriever utama, bisa text, vector, atau hybrid search

class TypesenseRetriever:
    """
    Simple retriever di atas Typesense dengan 3 mode:
        - text
        - vector
        - hybrid
    """
    """Fungsi Dibawah ___init___ adalah untuk inisialisasi retriever dengan nama collection dan jumlah hasil yang diambil (k)."""
    def __init__(
        self,
        collection_name: str = "chunks", # Nama collection Typesense yang akan digunakan untuk pencarian
        query_by: str = "content",  # Field yang akan dicari (text search), bisa diubah sesuai collection
        k: int = 10, # Jumlah hasil yang ingin diambil dari pencarian, default 10. Bisa diubah saat panggil search() juga.
    ) -> None:
        self.collection_name = collection_name  # Nama koleksi Typesense
        self.query_by = query_by  # Field yang digunakan untuk text search
        self.k = k  # Default jumlah hasil yang diambil
    # "k" adalah parameter yang menentukan berapa banyak hasil yang ingin diambil dari pencarian. Misalnya,
    # jika k=10, maka retriever akan mengembalikan 10 hasil teratas yang paling relevan den
    # gan query yang diberikan. Parameter ini bisa diatur saat 
    # inisialisasi retriever atau saat memanggil fungsi search() untuk fleksibilitas.


    """
    Jumlah hasil yang akan diambil.
    Ketika group_by digunakan, per_page merujuk pada jumlah grup yang akan diambil per halaman, agar paginasi tetap terjaga dengan benar.
    Default: 10
    CATATAN: Hanya hingga 250 hasil (atau grup hasil saat menggunakan group_by) yang dapat diambil per halaman.
    """
    """
    Analogi :
    Bayangkan kamu masuk ke rumah sakit dan minta:
    “Tolong tampilkan 10 dokter yang tersedia hari ini”
    Di sini:
    per_page = 10
    Artinya: 10 dokter ditampilkan dalam 1 halaman
    Kalau klik halaman berikutnya (page = 2).
    Dokter ke-11 sampai ke-20
    Jadi sederhananya:
    per_page = berapa banyak dokter yang ditaruh dalam satu halaman
    Defaultnya = 10 dokter per halaman
    Maksimal = 250 dokter per halaman
    """
    def _search_text(self, query: str, k: int | None = None) -> Dict[str, Any]:
        """
        Search text adalah pencarian keyword di field yang ditentukan oleh query_by.
        Biasanya lebih cepat, cocok untuk query yang sangat spesifik.
        """
        # Pencarian keyword biasa di field yang ditentukan
        return TYPESENSE_CLIENT.collections[self.collection_name].documents.search(
            {
                "q": query,  # Query string dari user
                "query_by": self.query_by,  # Field yang dicari (configurable)
                "per_page": k or self.k,  # Jumlah hasil
            }
        )
    "fakta : Exclude fields di Typesense adalah fitur untuk tidak mengindeks kolom tertentu dalam dokumen "
    def _search_vector(self, query: str, k: int | None = None) -> Dict[str, Any]:
        """
        Search vector adalah pencarian berbasis kemiripan embedding (vector similarity).
        Cocok untuk query yang maknanya luas atau tidak harus exact match.
        """
        # Generate embedding dari query
        embedding = _embed(query)
        k = k or self.k
        # Format vector_query sesuai format Typesense
        """
        Penjelasan sederhana:

        1. Mengubah list angka menjadi string yang dipisahkan dengan koma.
        Contoh:
        [0.12, -0.98, 0.44] "0.12,-0.98,0.44"

        2. Format akhir yang dikirim ke Typesense:
        vector:([0.12,-0.98,0.44], k:10)

        3. Penjelasan parameter:
        vector:               Menandakan ini adalah vector search
        [0.12,-0.98,0.44]     Query vector (embedding dari pertanyaan user)
        k:10                  Jumlah rumah sakit paling mirip (nearest neighbors) yang akan dicari

        Analogi Rumah Sakit:
        Bayangkan seorang pasien mencari rumah sakit yang paling sesuai dengan kebutuhannya.
        Kebutuhan pasien diubah menjadi angka-angka (embedding), misalnya:
        - Ada IGD
        - Spesialis jantung
        - Fasilitas rawat inap
        - Menerima BPJS

        Semua preferensi itu diubah menjadi vektor angka:
        [0.12, -0.98, 0.44, 0.77, 0.31]

        vector:([0.12,-0.98,0.44,0.77,0.31]) 
        Ini adalah representasi numerik dari kebutuhan pasien.

        k:10
        "Tolong carikan 10 rumah sakit yang paling mirip dengan kebutuhan ini."

        Sistem kemudian:
        1. Membandingkan vektor kebutuhan pasien
        2. Dengan vektor semua rumah sakit di database
        3. Menghitung tingkat kemiripan (similarity)
        4. Mengurutkan dari yang paling mirip hingga paling tidak mirip

        Hasilnya:
        10 rumah sakit dengan skor kemiripan tertinggi akan dikembalikan.
        """

        vector_query = "vector:([{}], k:{})".format(
            ",".join(str(x) for x in embedding),
            k,
        )
        # multi_search untuk vector search
        body = {
            "searches": [
                {
                    "collection": self.collection_name,
                    "q": "*",  # Query wildcard, semua dokumen
                    "vector_query": vector_query,
                    "per_page": k,
                }
            ]
        }
        multi = TYPESENSE_CLIENT.multi_search.perform(body)
        # multi_search returns {"results": [ ... ]}; ambil hasil pertama.
        return multi["results"][0]

    def _search_hybrid(
        self,
        query: str,
        k: int | None = None,
        alpha: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Search hybrid adalah gabungan pencarian keyword dan vector (semantic).
        Biasanya hasil lebih relevan, karena menggabungkan dua pendekatan sekaligus. yaitu dengan 
        tetap mempertahankan query keyword untuk memastikan hasil yang benar-benar relevan, sambil juga memanfaatkan 
        pencarian berbasis embedding untuk menangkap makna yang lebih luas dari query.
        """
        """
        Berikut ini adalah beberapa paramter baru yang saya pelajari dan saya tertarik :
        1. alpha: Parameter ini digunakan untuk mengatur keseimbangan antara pencarian berbasis keyword dan pencarian berbasis vector dalam mode hybrid. Nilai alpha berkisar antara 0 hingga 1, di mana:
        Secara default, Typesense menetapkan bobot 0,3 untuk peringkat pencarian vektor dan bobot
        0,7 untuk peringkat pencarian kata kunci.
        Anda dapat menyesuaikan bobot yang ditetapkan untuk peringkat
        pencarian vektor melalui opsi alpha dari parameter vector_query.
        analoginya :
        Menurut saya paling gampang membayangkannya seperti dua orang yang memberi rekomendasi.
        Satu orang menilai berdasarkan kata yang persis sama (keyword).
        Satu lagi menilai berdasarkan makna atau konteks (semantic/vector).
        Kalau alpha = 0.5, artinya saya percaya dua-duanya sama kuat.
        Kalau alpha = 0.3, berarti saya lebih percaya pencocokan kata langsung.
        Kalau alpha = 0.7, berarti saya lebih percaya pemahaman makna dibanding sekadar kata yang sama.
        Jadi alpha itu seperti mengatur seberapa besar kita mau percaya ke makna dibanding teks mentahnya.

        Jadi intinya menurut saya :
        Kamu ingin hasil yang seimbang antara keyword dan semantic alpha: 0.5.
        Kamu merasa hasil keyword lebih penting daripada semantic alpha: 0.3.
        Untuk fokus semantic (mis. query kompleks / natural language) alpha: 0.7 ke atas.
        fromat nya bisa seperti ini:
        "vector_query": "embedding:([], alpha: 0.8)",

        2. Distance Threshold
        Parameter ini digunakan untuk menyaring hasil pencarian berbasis vector 
        berdasarkan jarak (distance) antara query vector dan document vector. 
        Jarak ini biasanya dihitung menggunakan metrik seperti cosine similarity atau euclidean distance.
        Kita dapat menetapkan batas jarak vektor maksimum untuk hasil pencarian.
        Kita harus menetapkan nilai distance_threshold pada parameter vector_query.
        Analoginya:
        Misalnya saya cari dokter yang “mirip” dengan kebutuhan saya. Sistem akan menghitung jaraknya.
        Kalau jaraknya terlalu jauh (artinya tidak terlalu relevan), saya tidak mau ditampilkan.
        Jadi distance_threshold itu seperti batas:
        “Kalau kemiripannya di bawah ini, jangan tampilkan.”
        Semakin ketat nilainya, semakin selektif hasilnya.
        formnya bisa seperti ini:
        'vector_query' : 'embedding:([], distance_threshold:0.30)'
        

        3. Sorting hybrid matches on vector distance
        Secara default, hasil pencarian diurutkan berdasarkan skor pencarian kata kunci
        (keyword relevance). Namun, kita dapat memilih untuk mengurutkan hasil berdasarkan 
        jarak vektor (vector distance) dengan menetapkan parameter sort_by pada vector_query
        ke "vector_distance:asc".
        Jika kita ingin mengambil hasil pencarian kata kunci dan vektor,
        tetapi hanya mengurutkan hasil berdasarkan jarak vektor, 
        kita dapat menggunakan kata kunci pengurutan khusus _vector_distance dalam sort_b.
        analoginya :
        Secara default, hasil biasanya diurutkan berdasarkan kecocokan keyword dulu.
        Tapi kalau kita ubah ke vector_distance:asc, itu seperti bilang:
        Saya tidak peduli siapa yang cocok katanya paling banyak, 
        saya mau yang paling mirip maknanya muncul duluan.
        Jadi kita tetap pakai hybrid (dua sumber penilaian),
        tapi urutannya diprioritaskan berdasarkan kedekatan semantik.

        formnya bisa seperti ini:
        {
        "q": "chair",
        "query_by": "title,embedding",
        "sort_by": "popularity_score:desc,_vector_distance:asc"
        }


        3. Re-ranking Hybrid Matches
        Secara default, biasanya begini:
        Kalau dokumen ketemu dari keyword saja  hanya punya skor keyword.
        Kalau ketemu dari vector saja  hanya punya skor vector.
        Itu seperti ada dua daftar terpisah.
        Kalau rerank_hybrid_matches: true, sistem akan menghitung ulang semuanya supaya:
        Semua dokumen punya skor keyword
        Semua dokumen juga punya skor vector
        Jadi akhirnya semuanya dinilai dengan standar yang sama.

        Analogi sederhananya:
        Bayangkan kamu punya dua juri yang menilai sebuah pertunjukan:
        Juri pertama menilai berdasarkan penampilan (keyword relevance).
        Juri kedua menilai berdasarkan kesan keseluruhan (vector similarity).
        Kalau rerank_hybrid_matches: false, juri pertama hanya menilai penampilan
        dan juri kedua hanya menilai kesan keseluruhan, jadi mereka punya standar penilaian yang berbeda.
        Tapi kalau rerank_hybrid_matches: true, kedua juri menilai semua aspek pertunjukan, 
        jadi setiap peserta dinilai dengan standar yang sama oleh kedua juri.
        Ini membuat penilaian lebih adil dan konsisten, 
        karena semua peserta dinilai dengan kriteria yang sama, bukan hanya berdasarkan satu aspek saja.
        formatnya bisa seperti ini:
        "rerank_hybrid_matches": true,
       

        4. Searching with historical queries
        Kita dapat mengirimkan beberapa kueri sekaligus melalui parameter queries, sehingga sistem pencarian 
        vektor akan membentuk satu embedding gabungan berdasarkan bobot dari masing-masing kueri tersebut.
        Pendekatan ini bisa dimanfaatkan untuk menyesuaikan hasil pencarian, misalnya dengan mempertimbangkan 
        riwayat pencarian pengguna sebelumnya.
        Sebagai contoh, pencarian vektor dapat dilakukan menggunakan 
        embedding yang dihasilkan dari kombinasi kueri “smart phone” dan “apple ipad”.
        Selain itu, tersedia parameter opsional query_weights untuk menentukan tingkat pengaruh setiap kueri 
        dalam perhitungan tersebut. 
        Jika parameter query_weights tidak disertakan, maka seluruh kueri akan diperlakukan dengan bobot yang sama.
        analoginya :
        Misalnya:
        Hari ini saya cari smartphone,
        tapi kemarin saya juga sering cari Apple iPad.
        Sistem bisa menggabungkan dua niat itu jadi satu embedding gabungan.
        Kalau query_weights dipakai, itu seperti saya bilang:
        Yang hari ini lebih penting”
        atau Yang kemarin juga sama pentingnya
        Kalau tidak diisi, berarti semua dianggap setara.
        Jadi ini seperti kita mencari bukan cuma berdasarkan apa yang kita ketik sekarang,
        tapi juga berdasarkan pola minat sebelumnya — dengan tingkat pengaruh yang bisa diatur.
        contoh formatnya bisa seperti ini:
        {
        "vector_query": "embedding:([], queries:[smart phone, apple ipad], query_weights:[0.9, 0.1])"
        }

        """

        
        # Hybrid: generate embedding + tetap pakai query keyword
        embedding = _embed(query)
        k = k or self.k
        # alpha: 0.5 = 50% keyword + 50% vector (balanced)
        # Typesense default 0.3 terlalu keyword-heavy, hybrid ≈ text
        vector_query = "vector:([{}], k:{}, alpha:{})".format(
            ",".join(str(x) for x in embedding),
            k,
            alpha,
        )
        params: Dict[str, Any] = {
            "collection": self.collection_name,
            "q": query,  # Query keyword tetap dipakai
            "query_by": self.query_by,  # Field yang dicari (configurable)
            "per_page": k,
            "vector_query": vector_query,  # Sudah termasuk alpha di dalamnya
            "sort_by": "_vector_distance:asc",
            "rerank_hybrid_matches": True
            
        }
        body = {"searches": [params]}
        multi = TYPESENSE_CLIENT.multi_search.perform(body)
        return multi["results"][0]

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid",
        k: int | None = None,
        alpha: float = 0.5,
    ) -> Dict[str, Any]:
        # Pilih mode pencarian sesuai permintaan
        if mode == "text":
            return self._search_text(query, k=k)
        if mode == "vector":
            return self._search_vector(query, k=k)
        if mode == "hybrid":
            return self._search_hybrid(query, k=k, alpha=alpha)
        raise ValueError(f"Mode tidak dikenal: {mode}")  # Mode tidak dikenal


def simplify_hits(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Simplify hits adalah fungsi untuk mengambil bagian penting dari hasil pencarian Typesense.
    Typesense mengembalikan banyak informasi, tapi kita fokus ke id, content/fields, dan skor relevansi.
    Mendukung berbagai jenis collection (chunks, hospitals, faqs, doctors, dll).
    """
    out: List[Dict[str, Any]] = []
    # Fields yang tidak perlu ditampilkan sebagai detail (karena sudah dihandle terpisah atau terlalu besar)
    SKIP_FIELDS = {"id", "vector", "embed_text", "metadata", "content"}
    # Jumlah elemen vector yang ditampilkan (untuk preview)
    VECTOR_PREVIEW_COUNT = 5

    for hit in result.get("hits", []):
        doc = hit.get("document", {})

        # Cari konten utama: bisa field 'content' atau 'embed_text'
        content = doc.get("content") or doc.get("embed_text") or ""

        # Parse metadata jika ada
        meta_str = doc.get("metadata")
        metadata = None
        if isinstance(meta_str, str):
            try:
                metadata = json.loads(meta_str)
            except json.JSONDecodeError:
                metadata = meta_str  # Kalau gagal decode, pakai string as-is

        # Kumpulkan fields tambahan (selain yang di-skip)
        details = {}
        for key, val in doc.items():
            if key in SKIP_FIELDS:
                continue
            details[key] = val

        # Skor relevansi: text_match_info (text), vector_distance (vector), atau hybrid_search_info
        text_match = hit.get("text_match_info", {}).get("score") if hit.get("text_match_info") else None
        vector_distance = hit.get("vector_distance")
        hybrid_info = hit.get("hybrid_search_info")

        # Vector preview (hanya beberapa elemen pertama)
        vec = doc.get("vector", [])
        vector_preview = vec[:VECTOR_PREVIEW_COUNT] if vec else None
        vector_dim = len(vec) if vec else 0

        entry = {
            "id": doc.get("id"),
            "content": content,
            "embed_text": doc.get("embed_text", ""),
            "details": details if details else None,
            "metadata": metadata,
            "text_match_score": text_match,
            "vector_distance": vector_distance,
            "hybrid_info": hybrid_info,
            "vector_preview": vector_preview,
            "vector_dim": vector_dim,
        }
        out.append(entry)
    return out


