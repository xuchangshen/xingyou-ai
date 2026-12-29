import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4.1-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-v4")

CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "xingyou_knowledge"
CORPUS_PATH = BASE_DIR / "data" / "corpus.jsonl"
CHUNKS_PATH = BASE_DIR / "data" / "chunks.jsonl"
