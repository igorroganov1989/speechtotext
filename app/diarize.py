from __future__ import annotations

from typing import Any

import whisperx
from whisperx.diarize import DiarizationPipeline

from app.config import DEVICE, HF_TOKEN


def diarize_and_assign(
    audio_path: str,
    transcription: dict[str, Any],
    *,
    min_speakers: int = 2,
    max_speakers: int = 2,
    device: str | None = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Run pyannote via WhisperX and attach speaker labels to segments."""
    device = device or DEVICE
    hf_token = (hf_token or HF_TOKEN).strip()

    if not hf_token or hf_token.startswith("hf_your_token"):
        raise RuntimeError(
            "HF_TOKEN is missing. Set it in .env and accept pyannote licenses on Hugging Face."
        )

    audio = whisperx.load_audio(audio_path)
    diarize_model = DiarizationPipeline(token=hf_token, device=device)
    diarize_segments = diarize_model(
        audio,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    raw = transcription.get("raw") or {
        "segments": transcription.get("segments", []),
    }
    aligned = whisperx.assign_word_speakers(diarize_segments, raw)

    speakers_raw: list[dict[str, Any]] = []
    # diarize_segments may be Annotation-like or DataFrame depending on whisperx version
    try:
        for turn, _, speaker in diarize_segments.itertracks(yield_label=True):
            speakers_raw.append(
                {
                    "speaker": speaker,
                    "start": float(turn.start),
                    "end": float(turn.end),
                }
            )
    except Exception:
        try:
            for _, row in diarize_segments.iterrows():
                speakers_raw.append(
                    {
                        "speaker": str(row.get("speaker", "UNKNOWN")),
                        "start": float(row["start"]),
                        "end": float(row["end"]),
                    }
                )
        except Exception:
            speakers_raw = []

    conversation = []
    for seg in aligned.get("segments", []):
        conversation.append(
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "speaker": seg.get("speaker", "UNKNOWN"),
                "text": str(seg.get("text", "")).strip(),
            }
        )

    return {
        "file": audio_path,
        "speakers": speakers_raw,
        "segments": conversation,
    }
