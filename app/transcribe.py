from __future__ import annotations

from typing import Any

from faster_whisper import WhisperModel

from app.config import COMPUTE_TYPE, DEVICE, LANGUAGE, WHISPER_MODEL


def transcribe(
    audio_path: str,
    *,
    model_name: str | None = None,
    language: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> dict[str, Any]:
    """Transcription via faster-whisper (no speakers yet)."""
    model_name = model_name or WHISPER_MODEL
    language = language or LANGUAGE
    device = device or DEVICE
    compute_type = compute_type or COMPUTE_TYPE

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    segments_iter, _info = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments = [
        {
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
        }
        for seg in segments_iter
    ]

    return {
        "file": audio_path,
        "model": model_name,
        "language": language,
        "segments": segments,
    }
