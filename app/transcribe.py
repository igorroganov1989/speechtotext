from __future__ import annotations

from typing import Any

import librosa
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
    """Transcription via faster-whisper (audio loaded with librosa, no PyAV)."""
    model_name = model_name or WHISPER_MODEL
    language = language or LANGUAGE
    device = device or DEVICE
    compute_type = compute_type or COMPUTE_TYPE

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    # Python 3.14 / new PyAV may break faster-whisper decode_audio(metadata_errors=...)
    # so we decode with librosa and pass float32 PCM at 16 kHz.
    audio, _sr = librosa.load(audio_path, sr=16000, mono=True)

    segments_iter, _info = model.transcribe(
        audio,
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
