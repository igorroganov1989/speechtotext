from __future__ import annotations

from typing import Any

import librosa
import torch
from pyannote.audio import Pipeline

from app.config import DEVICE, HF_TOKEN


def _overlap(start1: float, end1: float, start2: float, end2: float) -> float:
    left = max(start1, start2)
    right = min(end1, end2)
    return max(0.0, right - left)


def diarize_and_assign(
    audio_path: str,
    transcription: dict[str, Any],
    *,
    min_speakers: int = 2,
    max_speakers: int = 2,
    device: str | None = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """
    Diarization via pyannote, then assign SPEAKER labels to Whisper segments
    by maximum time overlap (same approach as mentor batch script).
    """
    device = device or DEVICE
    hf_token = (hf_token or HF_TOKEN).strip()

    if not hf_token or hf_token.startswith("hf_your_token"):
        raise RuntimeError(
            "HF_TOKEN is missing. Set it in .env and accept pyannote licenses on Hugging Face."
        )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token,
    )
    pipeline.to(torch.device(device))

    audio, sample_rate = librosa.load(audio_path, sr=16000, mono=True)
    waveform = torch.from_numpy(audio).unsqueeze(0)

    diarization = pipeline(
        {"waveform": waveform, "sample_rate": sample_rate},
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    # Newer pyannote may return DiarizeOutput with .speaker_diarization
    annotation = getattr(diarization, "speaker_diarization", diarization)

    speakers_raw: list[dict[str, Any]] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speakers_raw.append(
            {
                "speaker": speaker,
                "start": float(turn.start),
                "end": float(turn.end),
            }
        )

    conversation: list[dict[str, Any]] = []
    for segment in transcription.get("segments", []):
        scores: dict[str, float] = {}
        for sp in speakers_raw:
            ov = _overlap(
                float(segment["start"]),
                float(segment["end"]),
                float(sp["start"]),
                float(sp["end"]),
            )
            if ov > 0:
                scores[sp["speaker"]] = scores.get(sp["speaker"], 0.0) + ov

        speaker = max(scores, key=scores.get) if scores else "UNKNOWN"
        conversation.append(
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "speaker": speaker,
                "text": str(segment.get("text", "")).strip(),
            }
        )

    return {
        "file": audio_path,
        "speakers": speakers_raw,
        "segments": conversation,
    }
