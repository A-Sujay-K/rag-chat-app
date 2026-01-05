"""
config.py — Centralized configuration loader.

All settings are loaded from a .env file (or environment variables).
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Provider Toggles ──
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower().strip()
EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower().strip()

# ── Paths ──
DATA_DIR: str = os.getenv("DATA_DIR", "./data")
CHROMA_DB_DIR: str = os.getenv("CHROMA_DB_DIR", "./chroma_db")
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "rag_documents")
