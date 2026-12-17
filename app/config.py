from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

AUDIO_DIR = ROOT_DIR / "audio"
OUT_DIR = ROOT_DIR / "out"
UPLOAD_DIR = ROOT_DIR / "uploads"

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_HOME = os.getenv("HF_HOME", "").strip()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
LANGUAGE = os.getenv("LANGUAGE", "ru")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

for path in (AUDIO_DIR, OUT_DIR, UPLOAD_DIR):
    path.mkdir(parents=True, exist_ok=True)

if HF_HOME:
    os.environ["HF_HOME"] = HF_HOME
