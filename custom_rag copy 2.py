
import os
from typing import Literal

from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from retriever import TypesenseRetriever, simplify_hits

# Inisialisasi model untuk agent dan penilai relevansi
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY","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")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
AGENT_MODEL_NAME = os.getenv("AGENT_MODEL", "openrouter/free")
AGENT_MODEL_PENILAI = os.getenv("AGENT_MODEL_PENILAI", "openrouter/free")
_DEFAULT_COLLECTION = os.getenv("RAG_COLLECTION", "hospitals")
_DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))



# Prompt untuk relevansi context
"""
G - Goal (Tujuan): Menentukan apa tujuan akhir dari permintaan. Apa yang ingin dicapai?
R - Request (Permintaan): Instruksi spesifik atau perintah yang harus dikerjakan oleh AI.
A - Action (Tindakan): Langkah-langkah atau peran (role) yang harus dilakukan AI. Misalnya, "Bertindaklah sebagai relevance of retrieved context to a user questio".
D - Details (Detail/Konteks): Informasi latar belakang, batasan, target audiens, atau informasi tambahan lainnya yang diperlukan.
E - Example (Contoh): Memberikan contoh format atau gaya jawaban yang diinginkan (zero-shot prompting). 
"""
"""
contoh dibawah ini adalah penerapan dari teknik prompting zero-shot prompting dengan menggunakan format GRADE (Goal, Request, Action, Details, Example) dan ChatPromptTemplate
untuk memberikan instruksi yang jelas kepada model dalam menilai relevansi konteks yang diambil dengan pertanyaan pengguna.
Karena kita menggunakan `with_structured_output`, kita HAPUS instruksi format JSON di dalam prompt karena model sudah akan mengembalikan output terstruktur otomatis.
"""

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""\
You are a grader assessing the relevance of a retrieved context to a user question.

Goal (Tujuan): Determine the relevance of the retrieved context to the user's question.
Request (Permintaan): Evaluate whether the context contains keywords or semantic meaning that can answer the question.
Action (Tindakan): Act as a strict and objective document grader.
Details (Detail/Konteks): You will be given a 'Retrieved context' and a 'User question'. A document is relevant if any part of it provides information directly related to the question.
Example (Contoh): You MUST respond with a JSON object containing a single key "is_relevant" with a boolean value. Set "is_relevant" to true if the context is relevant, or false if not.
Retrieved context:
{context}
Example output: {{"is_relevant": true}}
"""),
    HumanMessage(content="""\
User question:
{question}
"""),
])


"""
Section ini adalah few-shot prompting untuk mendefinisikan prompt yang digunakan untuk merewrite pertanyaan pengguna agar lebih jelas dan relevan untuk pencarian di Typesense.
- Prompt ini memberikan instruksi kepada model untuk melihat pertanyaan asli dari pengguna, memahami konteksnya, dan kemudian merewrite pertanyaan tersebut agar lebih jelas dan lebih mungkin untuk mendapatkan hasil yang relevan dari indeks lokal Typesense.
- Dengan merewrite pertanyaan, diharapkan model dapat menangkap maksud sebenarnya dari pertanyaan pengguna, terutama jika pertanyaan awalnya ambigu atau kurang spesifik, sehingga meningkatkan kemungkinan mendapatkan hasil yang relevan dari pencarian di Typesense.
"""


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""\
You are a healthcare search assistant backed by a local knowledge base 
containing hospital information, doctors, and FAQs.
Your task is to rewrite user questions so they are clearer, more specific, 
and optimized for retrieving relevant chunks from a local Typesense index.

Examples:

Original question: Where is Siloam Hospital located?
Rewritten question: What are the locations and addresses of Siloam Hospitals in Indonesia?

Original question: What inpatient rooms are available?
Rewritten question: What types of inpatient rooms are offered by Siloam Hospitals?

Original question: Is the blood supply safe in the hospital?
Rewritten question: What safety standards are used for blood supply at Siloam Hospitals?

Original question: What facilities does the hospital have?
Rewritten question: What medical facilities and centers of excellence are available at Siloam Hospitals?

Original question: Psychologist doctor in Yogyakarta?
Rewritten question: Which psychologists are available at Siloam Hospitals Yogyakarta?

Now rewrite the following user question. Reply ONLY with the rewritten question, nothing else.
"""),
    HumanMessage(content="Original question: {question}\nRewritten question:"),
])

"""
Section ini adalah teknik Generated Knowledge prompting untuk mendefinisikan prompt yang digunakan dalam proses generate jawaban final.
- Prompt ini memberikan instruksi kepada model untuk pertama-tama menghasilkan pengetahuan latar belakang yang berguna berdasarkan konteks yang diambil, dan kemudian menggunakan pengetahuan tersebut untuk menghasilkan jawaban akhir.
- Dengan pendekatan ini, model tidak hanya mengandalkan konteks yang diambil, tetapi juga dapat menginferensi atau mengekstrak fakta penting yang mungkin tidak secara eksplisit disebutkan dalam konteks, sehingga dapat memberikan jawaban yang lebih informatif dan relevan terhadap pertanyaan pengguna.
"""

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""\
You are an assistant for question-answering tasks over a local healthcare knowledge base.
Before answering the question, first generate useful background knowledge based on the 
retrieved context. Then use that generated knowledge to produce the final answer.

Instructions:
Step 1 — Knowledge Generation:
Extract or infer key facts, entities, and relationships from the provided context that may 
help answer the question. If the context is empty or insufficient, state that clearly.

Step 2 — Final Answer:
Use the generated knowledge together with the context to answer the user's question.
If the answer cannot be determined from the available data, say that you don't know 
based on the provided information.
Keep the final answer concise (maximum 3 sentences).

Output Format:
Generated Knowledge:
<your generated knowledge here>

Final Answer:
<your final answer here>
"""),
    HumanMessage(content="""\
Question:
{question}

Context:
{context}
"""),
])



# 3. MODELS & SCHEMAS
# Inisialisasi model untuk agent dan penilai relevansi
llm = ChatOpenAI(
    model=AGENT_MODEL_NAME,
    temperature=0,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)

llm_penilai = ChatOpenAI(
    model=AGENT_MODEL_PENILAI,
    temperature=0,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)

"""
class dibawah ini adalah definisi schema output menggunakan Pydantic BaseModel untuk hasil grading relevansi.
- jawaban: Field yang menyatakan relevansi dalam bentuk string, dengan deskripsi bahwa nilainya harus "yes" jika relevan atau "no" jika tidak relevan. 
- Berkat `with_structured_output`, output respons akan secara konsisten bertipe `GradeDocuments` walau tanpa format instruction eksplisit pada prompt.
"""

class GradeDocuments(BaseModel):
    """Relevance grade for a retrieved document."""
    is_relevant: bool = Field(description="true if the context is relevant to the question, false otherwise")


# 4.RETRIEVER TOOL
"""
Typesense retriever tool (local database search):
- Menggunakan data lokal yang sudah di-index ke Typesense collection (default: "chunks")
- Data lokal sudah di-index ke Typesense collection (default: "chunks")
- Typesense dijalankan dengan vektor (vector search / hybrid) dan pencarian teks (text search)
- build chunking dan indexing sudah dilakukan sebelumnya, sehingga tool ini fokus untuk pencarian saja
"""


# Inisialisasi retriever Typesense
"""_ts_retriever adalah instance dari TypesenseRetriever yang sudah dikonfigurasi dengan nama collection dan jumlah top_k hasil retrieval.
- collection_name: Nama collection di Typesense tempat data chunk disimpan. Default "chunks", bisa diubah lewat environment variable CHUNKS_COLLECTION."
- k: Jumlah hasil teratas yang ingin diambil dari pencarian. Default 5, bisa diubah lewat environment variable RAG_TOP_K. Parameter ini menentukan berapa banyak hasil
 yang akan dikembalikan oleh retriever untuk setiap query yang diberikan.
"""

_DEFAULT_QUERY_BY = os.getenv("RAG_QUERY_BY", "hospital,embed_text")

_ts_retriever = TypesenseRetriever(collection_name=_DEFAULT_COLLECTION, query_by=_DEFAULT_QUERY_BY, k=_DEFAULT_TOP_K)

"""
retrieve_chunks adalah tool yang digunakan untuk mencari dan mengembalikan potongan dokumen (chunks) dari Typesense berdasarkan query yang diberikan.
- query: String pertanyaan atau kata kunci yang ingin dicari dalam koleksi Typesense
- Fungsi ini menggunakan retriever yang sudah diinisialisasi (_ts_retriever) untuk melakukan pencarian dengan mode "hybrid", yang menggabungkan pencarian teks dan vektor.
- Hasil pencarian disederhanakan dengan fungsi simplify_hits, kemudian konten dari setiap chunk yang ditemukan digabungkan menjadi satu string panjang yang akan dikembalikan sebagai output.
- Output berupa string yang berisi konten dari chunk yang relevan, dipisahkan dengan garis "---" antar chunk. Jika tidak ada hasil yang ditemukan, akan mengembalikan string kosong.
"""

@tool
def retrieve_chunks(query: str) -> str:
    """Cari dan kembalikan potongan dokumen lokal dari Typesense."""
    hits = simplify_hits(_ts_retriever.search(query, mode="hybrid")) # Cari dengan mode hybrid
    if not hits:
        return "" # Kalau tidak ada hasil, return kosong
    # Gabungkan konten chunk jadi satu context panjang
    return "\n\n---\n\n".join(
        f"[chunk_id={h.get('id')} score={h.get('score')}]\n"
        f"{h.get('content', '')}"
        f"{f'\n[metadata]: {m}' if (m := h.get('metadata')) else ''}"
        for h in hits
    )


# 7. proses (Agent + RAG Flow)
"langgraph-hybrid-rag-tutorial.avif"

# 3. Node: Agent decide (generate_query_or_respond)
#    - Memutuskan: langsung jawab atau panggil tool `retrieve_chunks`

# Node agent: memutuskan apakah perlu retrieval atau langsung jawab

def generate_query_or_respond(state: MessagesState):
    """Panggil model untuk memutuskan: perlu retrieval atau langsung jawab.

    Jika perlu retrieval, model akan mengeluarkan tool_call ke `retrieve_chunks`.
    """
    return {"messages": [llm.bind_tools([retrieve_chunks]).invoke(state["messages"])]} # Bind tool dan invoke


def grade_documents(state: MessagesState) -> Literal["generate_answer", "rewrite_question"]:
    """Menentukan apakah context hasil retrieval relevan dengan pertanyaan."""
    # Cari pertanyaan asli user: ambil HumanMessage pertama
    question = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            question = msg.content
            break
    context = state["messages"][-1].content  # Ambil context hasil retrieval

    result: GradeDocuments = (GRADE_PROMPT | llm_penilai.with_structured_output(GradeDocuments, method="json_mode")).invoke(
        {"question": question, "context": context}
    )
    return "generate_answer" if result.is_relevant else "rewrite_question"

# Node rewrite pertanyaan: supaya retrieval lebih relevan
def rewrite_question(state: MessagesState):
    """Rewrite pertanyaan user supaya retrieval berikutnya lebih relevan."""
    question = state["messages"][0].content # Ambil pertanyaan user
    response = (REWRITE_PROMPT | llm).invoke({"question": question}) # Format prompt
    # Kembalikan sebagai HumanMessage baru, agar node berikutnya treat ini
    # seperti pertanyaan user yang sudah diperbaiki.
    return {"messages": [HumanMessage(content=response.content)]} # Kembalikan pesan baru

# Node generate jawaban final
def generate_answer(state: MessagesState):
    """Generate jawaban final dari konteks yang sudah lolos relevance check."""
    # Cari pertanyaan asli user: ambil HumanMessage pertama
    question = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            question = msg.content
            break
    context = state["messages"][-1].content # Ambil context hasil retrieval
    response = (GENERATE_PROMPT | llm).invoke({"question": question, "context": context}) # Format prompt
    return {"messages": [response]}# Kembalikan response


# ──────────────────────────────────────────────
# 6. BUILD GRAPH
# ──────────────────────────────────────────────
# proses graph LangGraph (Agent + RAG Flow)

def build_graph():
    wf = StateGraph(MessagesState)# Inisialisasi workflow
    # Tambahkan node ke graph
    wf.add_node("generate_query_or_respond", generate_query_or_respond)
    wf.add_node("retrieve", ToolNode([retrieve_chunks]))
    wf.add_node("rewrite_question", rewrite_question)
    wf.add_node("generate_answer", generate_answer)
    # Start: dari user question ke agent decide
    wf.add_edge(START, "generate_query_or_respond")
    # Agent decide: panggil tool atau langsung jawab
    wf.add_conditional_edges("generate_query_or_respond", tools_condition, {"tools": "retrieve", END: END})
    # Setelah retrieval, relevance check → tentukan langkah berikutnya
    wf.add_conditional_edges("retrieve", grade_documents)
    # generate_answer → END
    wf.add_edge("generate_answer", END)
    # rewrite_question → kembali ke agent decide
    wf.add_edge("rewrite_question", "generate_query_or_respond")
    # End: akhir workflow
    return wf.compile()


graph = build_graph()


# ──────────────────────────────────────────────
# 7. CLI ENTRYPOINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Agentic RAG (LangGraph + Typesense + OpenRouter) ===\n")
    while True:
        q = input("Pertanyaan (ketik 'exit' untuk keluar): ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            print("Pertanyaan tidak boleh kosong.\n")
            continue

        for chunk in graph.stream({"messages": [HumanMessage(content=q)]}):
            for node, update in chunk.items():
                msg = update["messages"][-1]
                print(f"[{node}] → {msg.type}: {msg.content}\n")
