# Model Configuration
# Centralized model initialization — shared instance for all nodes

"""
Model configuration file untuk RAG agents. Di sini kita inisialisasi model utama yang akan 
dipakai node, sehingga kita bisa dengan mudah ganti model atau setting tanpa harus edit di banyak tempat.

Dua model disediakan:
- response_model: Model utama (besar) untuk generate answer & orchestrator reasoning.
- lightweight_model: Model kecil/cepat untuk analyze_query (intent detection, normalisasi).
  Jika env LIGHTWEIGHT_MODEL tidak di-set, fallback ke response_model agar tetap jalan.
"""

import os
from langchain.chat_models import init_chat_model

# ── Model utama (besar) untuk reasoning & generate answer ──────────
AGENT_MODEL_NAME = os.getenv("AGENT_MODEL", "gpt-oss:120b-cloud")
response_model = init_chat_model(AGENT_MODEL_NAME, temperature=0, model_provider="ollama")

# ── Model ringan untuk analyze_query (intent detection & normalisasi) ──
LIGHTWEIGHT_MODEL_NAME = os.getenv("LIGHTWEIGHT_MODEL", AGENT_MODEL_NAME)
lightweight_model = init_chat_model(LIGHTWEIGHT_MODEL_NAME, temperature=0, model_provider="ollama")
