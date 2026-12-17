from __future__ import annotations

from typing import Any

import whisperx

from app.config import COMPUTE_TYPE, DEVICE, LANGUAGE, WHISPER_MODEL


def transcribe(
    audio_path: str,
    *,
    model_name: str | None = None,
    language: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> dict[str, Any]:
    """WhisperX transcription only (no speakers yet)."""
    model_name = model_name or WHISPER_MODEL
    language = language or LANGUAGE
    device = device or DEVICE
    compute_type = compute_type or COMPUTE_TYPE

    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
    )
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, language=language)

    return {
        "file": audio_path,
        "model": model_name,
        "language": language,
        "segments": [
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg["text"].strip(),
            }
            for seg in result.get("segments", [])
        ],
        "raw": result,
    }
