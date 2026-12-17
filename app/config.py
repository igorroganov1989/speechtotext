from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=True)

AUDIO_DIR = ROOT_DIR / "audio"
OUT_DIR = ROOT_DIR / "out"
UPLOAD_DIR = ROOT_DIR / "uploads"

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
LANGUAGE = os.getenv("LANGUAGE", "ru")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

for path in (AUDIO_DIR, OUT_DIR, UPLOAD_DIR):
    path.mkdir(parents=True, exist_ok=True)


def _resolve_hf_home() -> Path:
    """
    Prefer HF_HOME from .env only if the path is writable.
    Otherwise use ~/whisper-models under the current user.
    """
    raw = os.getenv("HF_HOME", "").strip()
    candidates: list[Path] = []
    if raw:
        candidates.append(Path(raw).expanduser())
    candidates.append(Path.home() / "whisper-models")

    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            test = path / ".write_test"
            test.write_text("ok", encoding="utf-8")
            test.unlink(missing_ok=True)
            return path
        except OSError:
            continue

    fallback = Path.home() / ".cache" / "huggingface"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


HF_HOME = str(_resolve_hf_home())
os.environ["HF_HOME"] = HF_HOME
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(HF_HOME) / "hub"))
