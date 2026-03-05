import os  # Untuk akses environment variable
from typing import Literal  # Untuk tipe literal pada return function

from langchain.tools import tool  # Dekorator untuk definisi tool
from langchain.chat_models import init_chat_model  # Inisialisasi model chat
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage  # Class resmi message LangChain
from langchain_core.prompts import (
    ChatPromptTemplate,  # Template prompt chat
    SystemMessagePromptTemplate,  # Template untuk SystemMessage
    HumanMessagePromptTemplate,  # Template untuk HumanMessage
)
from langgraph.graph import MessagesState, StateGraph, START, END  # Untuk workflow graph
from langgraph.prebuilt import ToolNode, tools_condition  # Node dan kondisi tool
from pydantic import BaseModel, Field  # Untuk validasi dan schema output

from retriever import TypesenseRetriever, simplify_hits  # Import retriever custom


# Daftar provider model yang didukung (catatan saja)
"""Supported providers: anthropic, azure_al, azure_openal, bedrock, bedrock converse, cohere, deepseek, fireworks, google_anthropic_vertex, 
google genal, google vertexal, groq, huggingface, ibm, 
mistralal, nvidia, ollama, openal, perplexity, together, upstage, xal"""

# Nama model agent utama, bisa diubah lewat env
AGENT_MODEL_NAME = "gpt-oss:120b-cloud"  # Default, override via AGENT_MODEL

# Inisialisasi model untuk agent dan penilai relevansi
response_model = init_chat_model(AGENT_MODEL_NAME, temperature=0, model_provider="ollama")  # Model utama untuk generate response
model_penilai = init_chat_model(AGENT_MODEL_NAME, temperature=0, model_provider="ollama")  # Model untuk grading relevansi


""""
Typesense retriever tool (local database search):
- Menggunakan data lokal yang sudah di-index ke Typesense collection (default: "chunks")
- Data lokal sudah di-index ke Typesense collection (default: "chunks")
- Typesense dijalankan dengan vektor (vector search / hybrid) dan pencarian teks (text search)
- build chunking dan indexing sudah dilakukan sebelumnya, sehingga tool ini fokus untuk pencarian saja
"""

#1. Inisialisasi extends: `retrieve_chunks`
# Nama collection dan jumlah top_k hasil retrieval, bisa diubah via env
_DEFAULT_COLLECTION = os.getenv("CHUNKS_COLLECTION", "faqs")  # Nama collection di Typesense, default "chunks"
_DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# Inisialisasi retriever Typesense
"""_ts_retriever adalah instance dari TypesenseRetriever yang sudah dikonfigurasi dengan nama collection dan jumlah top_k hasil retrieval.
- collection_name: Nama collection di Typesense tempat data chunk disimpan. Default "chunks", bisa diubah lewat environment variable CHUNKS_COLLECTION."
- k: Jumlah hasil teratas yang ingin diambil dari pencarian. Default 5, bisa diubah lewat environment variable RAG_TOP_K. Parameter ini menentukan berapa banyak hasil
 yang akan dikembalikan oleh retriever untuk setiap query yang diberikan.
"""
# query_by harus sesuai dengan field di schema collection Typesense.
# Collection "hospitals" punya field: hospital, alias, address, district, city, province, embed_text, vector, dll.
# Field "content" TIDAK ADA di schema hospitals — gunakan "embed_text" untuk text/hybrid search.
_ts_retriever = TypesenseRetriever(
    collection_name=_DEFAULT_COLLECTION,
    query_by="embed_text",  # Field yang dicari, harus cocok dengan schema collection
    k=_DEFAULT_TOP_K,
)

#2. Tool: `retrieve_chunks` (pencarian ke Typesense)
# Tool untuk retrieval chunk dari Typesense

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
    result = _ts_retriever.search(query, mode="hybrid")  # Cari dengan mode hybrid
    hits = simplify_hits(result)  # Sederhanakan hasil (format terbaru dari retriever.py)
    if not hits:
        return ""  # Kalau tidak ada hasil, return kosong

    # Gabungkan konten chunk jadi satu context panjang
    parts = []
    for h in hits:
        # Ambil skor relevansi sesuai format simplify_hits terbaru
        # simplify_hits mengembalikan: text_match_score, vector_distance, hybrid_info
        score_parts = []
        if h.get("text_match_score") is not None:
            score_parts.append(f"text_match={h['text_match_score']}")
        if h.get("vector_distance") is not None:
            score_parts.append(f"vector_dist={h['vector_distance']}")
        score_str = ", ".join(score_parts) if score_parts else "n/a"

        # Metadata
        meta = h.get("metadata") or {}
        meta_str = ""
        if meta:
            meta_str = f"\n[metadata]: {meta}"  # Tambahkan metadata jika ada

        # Details (field tambahan dari collection, misal nama, alamat, dsb)
        details = h.get("details") or {}
        details_str = ""
        if details:
            details_str = f"\n[details]: {details}"

        parts.append(
            f"[chunk_id={h.get('id')} {score_str}]\n{h.get('content','')}{meta_str}{details_str}"
        )

    return "\n\n---\n\n".join(parts)  # Pisahkan antar chunk


# Alias tool untuk dipakai di agent
retriever_tool = retrieve_chunks

# 3. Node: Agent decide (generate_query_or_respond)
#    - Memutuskan: langsung jawab atau panggil tool `retrieve_chunks`

# Node agent: memutuskan apakah perlu retrieval atau langsung jawab
def generate_query_or_respond(state: MessagesState):
    """Panggil model untuk memutuskan: perlu retrieval atau langsung jawab.

    Jika perlu retrieval, model akan mengeluarkan tool_call ke `retrieve_chunks`.
    """
    response = response_model.bind_tools([retriever_tool]).invoke(state["messages"])  # Bind tool dan invoke
    return {"messages": [response]}  # Kembalikan response

# Prompt untuk relevansi context
# Teknik: Zero-shot prompting dengan format GRADE (Goal, Request, Action, Details, Example)
# Menggunakan `with_structured_output` sehingga tidak perlu instruksi format JSON eksplisit di prompt.

GRADE_SYSTEM_PROMPT = """\
You are a grader assessing the relevance of a retrieved context to a user question.

Goal (Tujuan): Determine the relevance of the retrieved context to the user's question.
Request (Permintaan): Evaluate whether the context contains keywords or semantic meaning that can answer the question.
Action (Tindakan): Act as a strict and objective document grader.
Details (Detail/Konteks): A document is relevant if any part of it provides information directly related to the question.
Output: You MUST respond with a valid JSON object. Set 'is_relevant' to true if relevant, or false if not.
Example output: {{"is_relevant": true}}

Retrieved context:
{context}"""

GRADE_USER_PROMPT = "{question}"

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(GRADE_SYSTEM_PROMPT),  # Instruksi + context
    HumanMessagePromptTemplate.from_template(GRADE_USER_PROMPT),     # Hanya user question
])


# Schema output: boolean untuk validasi ketat, tanpa ambiguitas string.
class GradeDocuments(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved context is relevant to the question, False otherwise."
    )

# Batas maksimum rewrite agar tidak terjadi infinite loop
MAX_REWRITE_ATTEMPTS = 2

# Node relevansi: menentukan langkah selanjutnya
def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Menentukan apakah context hasil retrieval relevan dengan pertanyaan.
    
    Jika context kosong atau sudah mencapai batas rewrite, langsung generate answer
    agar user tetap mendapat respons (walaupun mungkin menjawab "tidak ditemukan").
    """
    # messages[0] = user question,
    # messages[-1] = ToolMessage dari `retrieve_chunks`
    question = state["messages"][0].content  # Ambil pertanyaan user
    context = state["messages"][-1].content  # Ambil context hasil retrieval

    # Hitung berapa kali rewrite sudah terjadi (cek jumlah HumanMessage setelah pesan pertama)
    rewrite_count = sum(
        1 for msg in state["messages"][1:]
        if isinstance(msg, HumanMessage)
    )

    # Jika sudah melebihi batas rewrite, paksa generate answer
    if rewrite_count >= MAX_REWRITE_ATTEMPTS:
        print(f"[grade_documents] Batas rewrite ({MAX_REWRITE_ATTEMPTS}x) tercapai, langsung generate answer.")
        return "generate_answer"

    # Jika context kosong, rewrite (tapi tetap dibatasi oleh counter di atas)
    if not context or not context.strip():
        print("[grade_documents] Context kosong, mencoba rewrite pertanyaan.")
        return "rewrite_question"

    # Gunakan method="json_mode" karena model Ollama tidak support native function calling.
    # json_mode memaksa model mengeluarkan JSON valid, bukan teks biasa.
    structured_llm = model_penilai.with_structured_output(GradeDocuments, method="json_mode")
    grade_chain = GRADE_PROMPT | structured_llm
    
    response = grade_chain.invoke({"question": question, "context": context})  # Invoke chain

    if response.is_relevant:
        return "generate_answer"  # Relevan → lanjut generate answer
    return "rewrite_question"  # Tidak relevan → rewrite pertanyaan



# 5. Rewrite Question (kalau retrieval pertama kali tidak relevan)
# Teknik: Few-shot prompting — merewrite pertanyaan agar lebih jelas dan optimal untuk pencarian Typesense.

REWRITE_PROMPT = """\
You are a healthcare search assistant backed by a local knowledge base \
containing hospital information, doctors, and FAQs.
Your task is to rewrite user questions so they are clearer, more specific, \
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

Now rewrite the following user question:
Original question:
{question}
Rewritten question:"""


# Node rewrite pertanyaan: supaya retrieval lebih relevan
def rewrite_question(state: MessagesState):
    """Rewrite pertanyaan user supaya retrieval berikutnya lebih relevan."""
    messages = state["messages"]
    question = messages[0].content  # Ambil pertanyaan user
    prompt = REWRITE_PROMPT.format(question=question)  # Format prompt
    response = response_model.invoke([HumanMessage(content=prompt)])  # Invoke model dengan HumanMessage resmi

    # Kembalikan sebagai HumanMessage baru, agar node berikutnya treat ini
    # seperti pertanyaan user yang sudah diperbaiki.
    return {"messages": [HumanMessage(content=response.content)]}  # Kembalikan pesan baru

# 6. Generate Final Answer
# Teknik: Generated Knowledge prompting — model menghasilkan background knowledge dulu, baru menjawab.
# Context masuk ke SystemMessage, question masuk ke HumanMessage.

GENERATE_SYSTEM_PROMPT = """\
You are an assistant for question-answering tasks over a local healthcare knowledge base.
Before answering the question, first generate useful background knowledge based on the \
retrieved context. Then use that generated knowledge to produce the final answer.

Instructions:
Step 1 — Knowledge Generation:
Extract or infer key facts, entities, and relationships from the provided context that may \
help answer the question. If the context is empty or insufficient, state that clearly.

Step 2 — Final Answer:
Use the generated knowledge together with the context to answer the users question.
If the answer cannot be determined from the available data, say that you don't know \
based on the provided information.
Keep the final answer concise (maximum 3 sentences).

Output Format:
Generated Knowledge:
Final Answer:

Retrieved context:
{context}"""


# Node generate jawaban final
def generate_answer(state: MessagesState):
    """Generate jawaban final menggunakan konteks yang sudah lolos relevance check."""
    question = state["messages"][0].content  # Ambil pertanyaan user
    context = state["messages"][-1].content  # Ambil context hasil retrieval
    response = response_model.invoke([
        SystemMessage(content=GENERATE_SYSTEM_PROMPT.format(context=context)),  # Instruksi + context
        HumanMessage(content=question),  # Hanya pertanyaan user
    ])
    return {"messages": [response]}  # Kembalikan response



# 7. proses (Agent + RAG Flow)
"langgraph-hybrid-rag-tutorial.avif"

# proses graph LangGraph (Agent + RAG Flow)
def build_graph():
    workflow = StateGraph(MessagesState)  # Inisialisasi workflow

    # Tambahkan node ke graph
    workflow.add_node("generate_query_or_respond", generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retriever_tool]))
    workflow.add_node("rewrite_question", rewrite_question)
    workflow.add_node("generate_answer", generate_answer)

    # Start: dari user question ke agent decide
    workflow.add_edge(START, "generate_query_or_respond")

    # Agent decide: panggil tool atau langsung jawab
    workflow.add_conditional_edges(
        "generate_query_or_respond",
        tools_condition,
        {
            "tools": "retrieve",  # Kalau ada tool_calls → ke node `retrieve`
            END: END,  # Kalau tidak ada tool_calls → selesai (jawab final)
        },
    )

    # Setelah retrieval, relevance check → tentukan langkah berikutnya
    workflow.add_conditional_edges(
        "retrieve",
        grade_documents,
    )

    # generate_answer → END
    workflow.add_edge("generate_answer", END)

    # rewrite_question → kembali ke agent decide
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    return workflow.compile()  # Compile graph



# Graph siap dipakai oleh aplikasi lain.
graph = build_graph()



# Contoh pemanggilan sederhana dari CLI
if __name__ == "__main__":
    # HumanMessage sudah di-import di top-level, tidak perlu import ulang

    print("\nRunning Agentic RAG (LangGraph + Typesense)\n")
    while True:
        question = input("Pertanyaan kamu (atau ketik 'exit' untuk keluar): ")  # Input dari user
        if question.strip().lower() in ["exit", "quit"]:
            print("Keluar dari chat.")
            break
        if not question.strip():
            print("Pertanyaan tidak boleh kosong. Silakan masukkan pertanyaan.")
            continue
        state = {"messages": [HumanMessage(content=question)]}  # Bungkus pertanyaan dengan class resmi
        for chunk in graph.stream(state):  # Stream hasil dari graph
            for node, update in chunk.items():
                msg = update["messages"][-1]
                content = getattr(msg, 'content', msg)
                # Handle output yang mengandung signature
                if isinstance(content, list) and content and isinstance(content[0], dict):
                    for item in content:
                        if 'extras' in item and 'signature' in item['extras']:
                            item = item.copy()
                            item['extras'] = {k: v for k, v in item['extras'].items() if k != 'signature'}
                    print(f"[{node}] -> {msg.type}: {content}\n")
                elif isinstance(content, dict) and 'extras' in content and 'signature' in content['extras']:
                    content = content.copy()
                    content['extras'] = {k: v for k, v in content['extras'].items() if k != 'signature'}
                    print(f"[{node}] -> {msg.type}: {content}\n")
                else:
                    print(f"[{node}] -> {msg.type}: {content}\n")

