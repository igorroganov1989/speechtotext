#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import AUDIO_DIR, WHISPER_MODEL
from app.pipeline import process_call


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calllab CLI: transcription + diarization + roles (+ optional LLM)"
    )
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        help="Path to audio file (default: first file in audio/)",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=WHISPER_MODEL,
        help="Whisper model: tiny/base/small/medium/large-v2/large-v3",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["inbound", "outbound"],
        default=None,
        help="Call direction hint for role mapping",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run Ollama analysis after diarization",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="MODEL",
        help="Run several models on the same file, e.g. --compare small medium large-v3",
    )
    args = parser.parse_args()

    if args.file:
        audio = Path(args.file)
    else:
        files = sorted(
            p
            for p in AUDIO_DIR.iterdir()
            if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
        )
        if not files:
            raise SystemExit(
                f"No audio in {AUDIO_DIR}. Put a .wav there or pass --file"
            )
        audio = files[0]

    models = args.compare or [args.model]

    for model in models:
        print("=" * 60)
        print(f"Processing {audio.name} with model={model}")
        print("=" * 60)
        result = process_call(
            audio,
            model_name=model,
            direction=args.direction,
            run_analysis=args.analyze,
        )
        print(json.dumps(
            {
                "out_dir": result["out_dir"],
                "elapsed_sec": result["elapsed_sec"],
                "mapping": result["mapping"],
                "segments": len(result["segments"]),
            },
            ensure_ascii=False,
            indent=2,
        ))


if __name__ == "__main__":
    main()
