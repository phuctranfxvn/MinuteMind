"""FastAPI app: upload, background transcription pipeline, SSE progress, results, exports."""

import asyncio
import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import diarize
import pipeline
from paths import data_dir, resource_dir

BASE_DIR = resource_dir()
JOBS_DIR = data_dir() / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
RECORDINGS_DIR = data_dir() / "recordings"
RECORDINGS_DIR.mkdir(exist_ok=True)
SETTINGS_PATH = data_dir() / "settings.json"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2GB
UPLOAD_CHUNK_SIZE = 1024 * 1024

app = FastAPI(title="MinuteMind")


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | recording | recorded | processing | done | error
    progress: float = 0.0
    stage: str = "Queued"
    chunks: List[Dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    model_used: Optional[str] = None
    segments: List[Dict] = field(default_factory=list)
    speaker_names: Dict[str, str] = field(default_factory=dict)
    has_recording: bool = False
    # Options captured from a live-recording session, kept around so a later
    # POST /live/{id}/transcribe knows how to process the stashed recording.
    pending_options: Optional[Dict] = None


JOBS: Dict[str, Job] = {}
JOB_QUEUE: "asyncio.Queue[str]" = asyncio.Queue()

# Live-recording bookkeeping that doesn't belong on the batch Job model:
# identify_speakers option, resampled chunk paths (for concat + diarization),
# and the running duration offset for timestamping new segments.
LIVE_STATE: Dict[str, Dict] = {}


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


async def worker_loop() -> None:
    loop = asyncio.get_event_loop()
    while True:
        job_id = await JOB_QUEUE.get()
        job = JOBS.get(job_id)
        if job is None:
            JOB_QUEUE.task_done()
            continue

        job.status = "processing"
        d = job_dir(job_id)
        input_path = next(d.glob("input.*"), None)

        def progress_cb(pct: float, stage: str, chunks: Optional[List[Dict]] = None) -> None:
            job.progress = pct
            job.stage = stage
            if chunks is not None:
                job.chunks = chunks

        try:
            if input_path is None:
                raise RuntimeError("Uploaded file not found on disk.")
            options = json.loads((d / "options.json").read_text())
            result = await loop.run_in_executor(
                None, pipeline.process_job, d, input_path, options, progress_cb,
            )
            job.segments = result["segments"]
            job.warnings = result["warnings"]
            job.model_used = result["model_used"]
            job.status = "done"
            job.progress = 100
            job.stage = "Done"
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
        finally:
            shutil.rmtree(d, ignore_errors=True)
            if job.pending_options is not None and not job.pending_options.get("save_recording", True):
                (RECORDINGS_DIR / f"{job_id}.wav").unlink(missing_ok=True)
            JOB_QUEUE.task_done()


@app.on_event("startup")
async def on_startup() -> None:
    asyncio.create_task(worker_loop())


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/config")
async def get_config() -> JSONResponse:
    reason = diarize.diarization_unavailable_reason()
    return JSONResponse({
        "ffmpeg_ok": pipeline.check_ffmpeg(),
        "diarization_available": reason is None,
        "diarization_reason": reason,
    })


def read_settings() -> Dict:
    if not SETTINGS_PATH.exists():
        return {}
    try:
        return json.loads(SETTINGS_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def write_settings(settings: Dict) -> None:
    SETTINGS_PATH.write_text(json.dumps(settings))


@app.get("/settings")
async def get_settings() -> JSONResponse:
    settings = read_settings()
    return JSONResponse({"hf_token_set": bool(settings.get("hf_token"))})


@app.post("/settings")
async def post_settings(body: Dict[str, str]) -> JSONResponse:
    token = (body.get("hf_token") or "").strip()
    settings = read_settings()
    if token:
        settings["hf_token"] = token
    else:
        settings.pop("hf_token", None)
    write_settings(settings)
    return JSONResponse({"hf_token_set": bool(settings.get("hf_token"))})


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    use_vad: bool = Form(True),
    separate_vocals: bool = Form(False),
    identify_speakers: bool = Form(True),
    test_first_minute: bool = Form(False),
) -> JSONResponse:
    if not pipeline.check_ffmpeg():
        raise HTTPException(status_code=503, detail="ffmpeg is not installed on the server. Install it with 'brew install ffmpeg'.")

    job_id = uuid.uuid4().hex
    d = job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename or "upload").suffix or ".bin"
    dest = d / f"input{suffix}"

    size = 0
    try:
        with open(dest, "wb") as out:
            while chunk := await file.read(UPLOAD_CHUNK_SIZE):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds the 2GB upload limit.")
                out.write(chunk)
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    finally:
        await file.close()

    options = {
        "use_vad": use_vad,
        "separate_vocals": separate_vocals,
        "identify_speakers": identify_speakers,
        "test_first_minute": test_first_minute,
    }
    (d / "options.json").write_text(json.dumps(options))

    JOBS[job_id] = Job(id=job_id, stage="Queued")
    await JOB_QUEUE.put(job_id)
    return JSONResponse({"job_id": job_id})


@app.post("/live/start")
async def live_start(body: Dict[str, bool]) -> JSONResponse:
    if not pipeline.check_ffmpeg():
        raise HTTPException(status_code=503, detail="ffmpeg is not installed on the server. Install it with 'brew install ffmpeg'.")

    job_id = uuid.uuid4().hex
    d = job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)

    JOBS[job_id] = Job(id=job_id, status="recording", stage="Recording")
    LIVE_STATE[job_id] = {
        "identify_speakers": bool(body.get("identify_speakers")),
        "save_recording": bool(body.get("save_recording")),
        "live_transcribe": bool(body.get("live_transcribe")),
        "chunk_paths": [],
        "next_index": 0,
        "offset": 0.0,
    }
    return JSONResponse({"job_id": job_id})


@app.websocket("/live/{job_id}")
async def live_ws(websocket: WebSocket, job_id: str) -> None:
    job = JOBS.get(job_id)
    state = LIVE_STATE.get(job_id)
    if job is None or state is None or job.status != "recording":
        await websocket.close(code=4404)
        return

    await websocket.accept()
    loop = asyncio.get_event_loop()
    d = job_dir(job_id)

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                idx = state["next_index"]
                state["next_index"] += 1
                raw_path = d / f"raw_{idx:04d}.wav"
                chunk_path = d / f"chunk_{idx:04d}.wav"
                raw_path.write_bytes(raw_bytes)

                await loop.run_in_executor(None, pipeline.convert_to_wav, raw_path, chunk_path)
                raw_path.unlink(missing_ok=True)
                state["chunk_paths"].append(chunk_path)

                if state["live_transcribe"]:
                    duration = await loop.run_in_executor(None, pipeline.wav_duration_seconds, chunk_path)
                    speech = await loop.run_in_executor(None, pipeline.has_speech, chunk_path)
                    new_segments: List[Dict] = []
                    if speech:
                        new_segments = await loop.run_in_executor(
                            None, pipeline.transcribe_wav_file, chunk_path, state["offset"],
                        )
                        job.segments.extend(new_segments)
                    state["offset"] += duration

                    if new_segments:
                        await websocket.send_text(json.dumps({"type": "partial", "segments": new_segments}))
                continue

            text = message.get("text")
            if text is not None:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = {}
                if parsed.get("type") == "stop":
                    break

        await _finalize_live(job, state, d, websocket)
    except Exception as exc:
        job.status = "error"
        job.error = str(exc)
        try:
            await websocket.send_text(json.dumps({"type": "error", "error": str(exc)}))
        except Exception:
            pass
    finally:
        LIVE_STATE.pop(job_id, None)
        shutil.rmtree(d, ignore_errors=True)


async def _finalize_live(job: Job, state: Dict, d: Path, websocket: WebSocket) -> None:
    job.status = "processing"
    job.stage = "Finalizing"
    loop = asyncio.get_event_loop()

    chunk_paths: List[Path] = state["chunk_paths"]
    identify_speakers = bool(state.get("identify_speakers"))
    save_recording = bool(state.get("save_recording"))

    if not state.get("live_transcribe"):
        # Real-time transcription was skipped: just stash the recording so
        # the user can trigger transcription later via the Transcribe button.
        if chunk_paths:
            full_wav = d / "full.wav"
            await loop.run_in_executor(None, pipeline.concat_wavs, chunk_paths, full_wav)
            shutil.move(str(full_wav), str(RECORDINGS_DIR / f"{job.id}.wav"))
        job.pending_options = {"identify_speakers": identify_speakers, "save_recording": save_recording}
        job.has_recording = save_recording
        job.status = "recorded"
        job.stage = "Recorded — click Transcribe to start"
        try:
            await websocket.send_text(json.dumps({"type": "recorded", "job_id": job.id}))
        except Exception:
            pass
        return

    needs_full_wav = chunk_paths and (identify_speakers or save_recording)
    full_wav: Optional[Path] = None
    if needs_full_wav:
        full_wav = d / "full.wav"
        await loop.run_in_executor(None, pipeline.concat_wavs, chunk_paths, full_wav)

    if identify_speakers and full_wav is not None:
        reason = diarize.diarization_unavailable_reason()
        if reason:
            job.warnings.append(f"Speaker identification skipped: {reason}")
        else:
            job.stage = "Identifying speakers"
            try:
                turns = await loop.run_in_executor(None, diarize.diarize, full_wav)
                diarize.assign_speakers(job.segments, turns)
            except Exception as exc:
                job.warnings.append(f"Speaker identification failed, continuing without it: {exc}")

    if save_recording and full_wav is not None:
        recording_path = RECORDINGS_DIR / f"{job.id}.wav"
        shutil.move(str(full_wav), str(recording_path))
        job.has_recording = True

    job.status = "done"
    job.progress = 100
    job.stage = "Done"
    try:
        await websocket.send_text(json.dumps({"type": "done", "job_id": job.id}))
    except Exception:
        pass


def _job_or_404(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id")
    return job


@app.get("/progress/{job_id}")
async def progress(job_id: str) -> StreamingResponse:
    _job_or_404(job_id)

    async def event_stream():
        while True:
            job = JOBS.get(job_id)
            if job is None:
                yield f"data: {json.dumps({'status': 'error', 'error': 'Unknown job id'})}\n\n"
                return
            payload = {
                "status": job.status,
                "progress": job.progress,
                "stage": job.stage,
                "chunks": job.chunks,
                "warnings": job.warnings,
                "error": job.error,
            }
            yield f"data: {json.dumps(payload)}\n\n"
            if job.status in ("done", "error"):
                return
            await asyncio.sleep(1)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _display_segments(job: Job) -> List[Dict]:
    out = []
    for seg in job.segments:
        speaker = seg.get("speaker")
        display_name = job.speaker_names.get(speaker, speaker) if speaker else None
        out.append({**seg, "speaker_display": display_name})
    return out


@app.get("/result/{job_id}")
async def result(job_id: str) -> JSONResponse:
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job is not finished (status: {job.status})")
    return JSONResponse({
        "job_id": job.id,
        "model_used": job.model_used,
        "warnings": job.warnings,
        "segments": _display_segments(job),
        "speaker_names": job.speaker_names,
        "has_recording": job.has_recording,
    })


@app.get("/live/{job_id}/recording")
async def live_recording(job_id: str) -> FileResponse:
    job = _job_or_404(job_id)
    if not job.has_recording:
        raise HTTPException(status_code=404, detail="No recording was saved for this job.")
    path = RECORDINGS_DIR / f"{job_id}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Recording file not found on disk.")
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}.wav")


@app.post("/live/{job_id}/transcribe")
async def live_transcribe(job_id: str) -> JSONResponse:
    job = _job_or_404(job_id)
    if job.status != "recorded":
        raise HTTPException(status_code=409, detail=f"Job is not ready for transcription (status: {job.status})")
    if not pipeline.check_ffmpeg():
        raise HTTPException(status_code=503, detail="ffmpeg is not installed on the server. Install it with 'brew install ffmpeg'.")

    recording_path = RECORDINGS_DIR / f"{job_id}.wav"
    if not recording_path.exists():
        raise HTTPException(status_code=404, detail="No recording found to transcribe.")

    d = job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(str(recording_path), str(d / "input.wav"))

    options = {
        "use_vad": True,
        "separate_vocals": False,
        "identify_speakers": (job.pending_options or {}).get("identify_speakers", True),
        "test_first_minute": False,
    }
    (d / "options.json").write_text(json.dumps(options))

    job.status = "queued"
    job.stage = "Queued"
    job.progress = 0
    job.segments = []
    job.chunks = []
    job.warnings = []
    job.error = None
    await JOB_QUEUE.put(job_id)
    return JSONResponse({"job_id": job.id})


@app.post("/rename_speaker/{job_id}")
async def rename_speaker(job_id: str, body: Dict[str, str]) -> JSONResponse:
    job = _job_or_404(job_id)
    old, new = body.get("old"), body.get("new")
    if not old or not new:
        raise HTTPException(status_code=400, detail="Both 'old' and 'new' names are required.")
    job.speaker_names[old] = new
    return JSONResponse({"speaker_names": job.speaker_names})


def _fmt_ts(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"


def _fmt_srt_ts(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    ms = int(round((s - int(s)) * 1000))
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{ms:03d}"


def _speaker_label(job: Job, speaker: Optional[str]) -> str:
    if not speaker:
        return ""
    return job.speaker_names.get(speaker, speaker)


@app.get("/download/{job_id}/{fmt}")
async def download(job_id: str, fmt: str) -> PlainTextResponse:
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job is not finished (status: {job.status})")

    if fmt == "txt":
        lines = []
        for seg in job.segments:
            label = _speaker_label(job, seg.get("speaker"))
            prefix = f"[{_fmt_ts(seg['start'])} - {_fmt_ts(seg['end'])}] "
            if label:
                prefix += f"{label}: "
            lines.append(prefix + seg["text"])
        content = "\n".join(lines)
        media_type = "text/plain"
    elif fmt == "srt":
        lines = []
        for i, seg in enumerate(job.segments, start=1):
            label = _speaker_label(job, seg.get("speaker"))
            text = f"{label}: {seg['text']}" if label else seg["text"]
            lines.append(str(i))
            lines.append(f"{_fmt_srt_ts(seg['start'])} --> {_fmt_srt_ts(seg['end'])}")
            lines.append(text)
            lines.append("")
        content = "\n".join(lines)
        media_type = "application/x-subrip"
    elif fmt == "json":
        content = json.dumps({
            "model_used": job.model_used,
            "segments": _display_segments(job),
            "speaker_names": job.speaker_names,
        }, ensure_ascii=False, indent=2)
        media_type = "application/json"
    else:
        raise HTTPException(status_code=400, detail="Format must be one of: txt, srt, json")

    headers = {"Content-Disposition": f'attachment; filename="{job_id}.{fmt}"'}
    return PlainTextResponse(content, media_type=media_type, headers=headers)
