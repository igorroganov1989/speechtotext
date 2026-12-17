from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.config import OUT_DIR, UPLOAD_DIR, WHISPER_MODEL
from app.pipeline import process_call

app = FastAPI(
    title="Calllab",
    description="Research API: transcription + diarization + roles + optional LLM analysis",
    version="0.1.0",
)

JOBS: dict[str, dict[str, Any]] = {}


def _run_job(
    job_id: str,
    audio_path: Path,
    model_name: str,
    direction: str | None,
    run_analysis: bool,
) -> None:
    JOBS[job_id]["status"] = "running"
    try:
        result = process_call(
            audio_path,
            model_name=model_name,
            direction=direction or None,
            run_analysis=run_analysis,
            out_dir=OUT_DIR / job_id,
        )
        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["result"] = result
    except Exception as exc:  # noqa: BLE001 — research scaffold
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["error"] = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process")
async def process(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Form(default=WHISPER_MODEL),
    direction: str = Form(default=""),
    analyze: bool = Form(default=False),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    job_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename).suffix or ".wav"
    dest = UPLOAD_DIR / f"{job_id}{suffix}"

    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    JOBS[job_id] = {
        "status": "queued",
        "file": file.filename,
        "model": model,
        "direction": direction or None,
        "analyze": analyze,
    }

    background_tasks.add_task(
        _run_job,
        job_id,
        dest,
        model,
        direction or None,
        analyze,
    )

    return JSONResponse(
        {
            "job_id": job_id,
            "status": "queued",
            "check": f"/jobs/{job_id}",
        }
    )


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, **job}
