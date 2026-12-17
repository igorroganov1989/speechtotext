from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.analyze import analyze_with_ollama
from app.config import OUT_DIR, WHISPER_MODEL
from app.diarize import diarize_and_assign
from app.roles import assign_roles, detect_direction_from_filename
from app.transcribe import transcribe


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def process_call(
    audio_path: str | Path,
    *,
    model_name: str | None = None,
    direction: str | None = None,
    run_analysis: bool = False,
    min_speakers: int = 2,
    max_speakers: int = 2,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Full research pipeline:
    audio -> transcription -> diarization -> roles -> (optional) LLM analysis
    """
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    model_name = model_name or WHISPER_MODEL
    direction = direction or detect_direction_from_filename(audio_path.name)

    run_name = f"{audio_path.stem}__{model_name}"
    target = Path(out_dir) if out_dir else OUT_DIR / run_name
    target.mkdir(parents=True, exist_ok=True)

    started = time.time()

    transcription = transcribe(str(audio_path), model_name=model_name)
    _write_json(target / "transcription.json", {
        "file": audio_path.name,
        "model": model_name,
        "segments": transcription["segments"],
    })

    diarized = diarize_and_assign(
        str(audio_path),
        transcription,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    _write_json(target / "diarization.json", {
        "file": audio_path.name,
        "speakers": diarized["speakers"],
    })
    _write_json(target / "conversation.json", {
        "file": audio_path.name,
        "segments": diarized["segments"],
    })

    roles = assign_roles({"segments": diarized["segments"]}, direction=direction)
    _write_json(target / "roles.json", roles)

    analysis = None
    if run_analysis:
        analysis = analyze_with_ollama(roles["segments"])
        _write_json(target / "analysis.json", analysis)

    result = {
        "file": audio_path.name,
        "model": model_name,
        "direction": direction,
        "elapsed_sec": round(time.time() - started, 2),
        "out_dir": str(target),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "mapping": roles["mapping"],
        "segments": roles["segments"],
        "analysis": analysis,
    }
    _write_json(target / "result.json", result)

    # human-readable dialog
    lines = []
    for seg in roles["segments"]:
        lines.append(
            f"[{seg['start']:.2f}-{seg['end']:.2f}] "
            f"{seg.get('role', seg.get('speaker'))}: {seg.get('text', '')}"
        )
    (target / "conversation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return result
