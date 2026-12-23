"""Set environment variables before starting the server or an evaluation."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
STATIC = ROOT / "static"
SAMPLE = ROOT / "data" / "Sound.pdf"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "80"))
OVERLAP = 30
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.687"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.745"))
