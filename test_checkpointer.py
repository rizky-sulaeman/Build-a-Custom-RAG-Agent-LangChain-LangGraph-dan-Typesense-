"""
Test Checkpointer — Verifikasi LangGraph State Persistence via MongoDB

Skenario:
1. Kirim request pertama → print state
2. Kirim request kedua dengan thread_id yang sama
3. Cek apakah state lama ikut terbaca
4. Kalau state lama muncul → BERHASIL ✅

Jalankan:
    python test_checkpointer.py
    
Pastikan server FastAPI berjalan di port 8002 sebelum menjalankan test ini.
"""

import requests
import json
import time

BASE_URL = "http://localhost:8002/api/v1"

# ── Warna untuk terminal output ──────────────────────────────────
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

DIVIDER = f"{CYAN}{'═' * 70}{RESET}"
DIVIDER_THIN = f"{CYAN}{'─' * 70}{RESET}"


def print_header(title):
    print(f"\n{DIVIDER}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{DIVIDER}\n")


def print_step(step_num, description):
    print(f"{BOLD}{YELLOW}  STEP {step_num}: {description}{RESET}")
    print(f"{DIVIDER_THIN}")


def print_state(label, data, indent=4):
    prefix = " " * indent
    print(f"{prefix}{BOLD}{label}:{RESET}")
    if isinstance(data, dict):
        print(f"{prefix}{json.dumps(data, indent=2, ensure_ascii=False)}")
    else:
        print(f"{prefix}{data}")
    print()


def test_checkpointer():
    """Test utama: kirim 2 request dengan thread_id sama, cek state persistence."""

    THREAD_ID = "test-checkpointer-thread-001"

    print_header("🧪 TEST CHECKPOINTER (LangGraph + MongoDB)")
    print(f"  Thread ID: {BOLD}{THREAD_ID}{RESET}")
    print(f"  Base URL : {BASE_URL}")
    print()

    # ── STEP 1: Kirim request pertama ─────────────────────────────
    print_step(1, "Kirim REQUEST PERTAMA")
    payload_1 = {"text": "Siapa dokter spesialis jantung di Siloam?", "thread_id": THREAD_ID}
    print(f"    Payload: {json.dumps(payload_1, ensure_ascii=False)}")
    print()

    try:
        resp_1 = requests.post(f"{BASE_URL}/chatbot", json=payload_1, timeout=20)
        resp_1.raise_for_status()
        data_1 = resp_1.json()
        print_state("Response #1", data_1)
    except Exception as e:
        print(f"    {RED}❌ Request pertama GAGAL: {e}{RESET}")
        return

    # ── STEP 2: Cek state setelah request pertama ──────────────────
    print_step(2, "Cek STATE setelah request pertama")
    try:
        state_1 = requests.get(f"{BASE_URL}/chatbot/state/{THREAD_ID}", timeout=20)
        state_1.raise_for_status()
        state_data_1 = state_1.json()
        print_state("State setelah Request #1", state_data_1)

        if state_data_1.get("has_state"):
            print(f"    {GREEN}✅ State TERSIMPAN di MongoDB setelah request pertama{RESET}")
        else:
            print(f"    {RED}❌ State TIDAK tersimpan — checkpointer mungkin tidak aktif{RESET}")
            return
    except Exception as e:
        print(f"    {RED}❌ Get state gagal: {e}{RESET}")
        return

    print()
    time.sleep(1)  # Jeda sebentar supaya jelas di log

    # ── STEP 3: Kirim request kedua dengan thread_id SAMA ──────────
    print_step(3, "Kirim REQUEST KEDUA (thread_id SAMA)")
    payload_2 = {"text": "Berapa nomor telepon rumah sakitnya?", "thread_id": THREAD_ID}
    print(f"    Payload: {json.dumps(payload_2, ensure_ascii=False)}")
    print()

    try:
        resp_2 = requests.post(f"{BASE_URL}/chatbot", json=payload_2, timeout=120)
        resp_2.raise_for_status()
        data_2 = resp_2.json()
        print_state("Response #2", data_2)
    except Exception as e:
        print(f"    {RED}❌ Request kedua GAGAL: {e}{RESET}")
        return

    # ── STEP 4: Cek state setelah request kedua ────────────────────
    print_step(4, "Cek STATE setelah request kedua — apakah state lama IKUT TERBACA?")
    try:
        state_2 = requests.get(f"{BASE_URL}/chatbot/state/{THREAD_ID}", timeout=30)
        state_2.raise_for_status()
        state_data_2 = state_2.json()
        print_state("State setelah Request #2", state_data_2)
    except Exception as e:
        print(f"    {RED}❌ Get state gagal: {e}{RESET}")
        return

    # ── VERIFIKASI FINAL ───────────────────────────────────────────
    print_header("📊 HASIL VERIFIKASI")

    if not state_data_2.get("has_state"):
        print(f"  {RED}❌ GAGAL — State tidak ditemukan setelah request kedua{RESET}")
        return

    values = state_data_2.get("values", {})
    messages_count = values.get("messages_count", 0)
    node_results_count = values.get("node_results_count", 0)

    print(f"  Thread ID          : {THREAD_ID}")
    print(f"  Has State          : {state_data_2.get('has_state')}")
    print(f"  Messages Count     : {messages_count}")
    print(f"  Node Results Count : {node_results_count}")
    print(f"  User Text (latest) : {values.get('user_text')}")
    print(f"  Intents (latest)   : {values.get('intents')}")
    print()

    # State lama terbaca jika messages bertambah (accumulate via operator.add)
    # Request 1 menghasilkan beberapa messages, request 2 menambah lagi
    if messages_count > 3:
        print(f"  {GREEN}{BOLD}✅ BERHASIL! State lama TERBACA — messages terakumulasi ({messages_count} messages){RESET}")
        print(f"  {GREEN}   Checkpointer LangGraph + MongoDB berfungsi dengan benar.{RESET}")
    else:
        print(f"  {YELLOW}⚠️  Messages count = {messages_count}.{RESET}")
        print(f"  {YELLOW}   State tersimpan tapi belum terlihat akumulasi dari request sebelumnya.{RESET}")
        print(f"  {YELLOW}   Periksa apakah graph menggunakan Annotated[List, operator.add] pada messages di RAGState.{RESET}")

    print(f"\n{DIVIDER}\n")


if __name__ == "__main__":
    test_checkpointer()
