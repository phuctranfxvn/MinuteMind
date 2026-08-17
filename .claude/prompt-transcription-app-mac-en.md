# Prompt: Vietnamese transcription web app, optimized for Mac Apple Silicon (M1 Pro)

Copy everything between the two horizontal rules into Claude Code / Cursor / your AI coding tool:

---

Build me a web app that transcribes Vietnamese audio, running locally on a Mac with an Apple Silicon M1 Pro chip. Context: I have long interview recordings (m4a, close to 2 hours each) that need to be transcribed with speaker identification. The whole pipeline must use Apple's Metal GPU where possible instead of pure CPU.

## Stack

- Backend: Python 3.10+, FastAPI, run with uvicorn.
- Frontend: a single HTML + vanilla JS page served by FastAPI, no framework. The page has: an upload area (drag-and-drop or file picker), processing options, a percentage progress bar, a results area, and download buttons.
- Processing runs as a background task; each upload gets a job id. The frontend receives progress via SSE (`/progress/{job_id}`) or polling every 1 second. Never process synchronously inside the upload request.

## Transcription: PhoWhisper on mlx-whisper (Metal GPU)

- Use `mlx-whisper` (Apple MLX framework) instead of faster-whisper, because CTranslate2 has no Metal support and would run CPU-only on this machine. mlx-whisper runs on the M1 Pro's GPU.
- The model is VinAI's `vinai/PhoWhisper-large` (fine-tuned Whisper for Vietnamese). It must be converted to MLX format once. Write a `convert_model.py` step (or a make target) that uses the whisper conversion script from Apple's `ml-explore/mlx-examples` repo (the `whisper/convert.py` script) to convert `vinai/PhoWhisper-large` to `models/phowhisper-large-mlx` with float16 weights. Check that repo's current README for the exact flags rather than guessing.
- Transcribe each audio chunk with `mlx_whisper.transcribe(chunk_path, path_or_hf_repo="models/phowhisper-large-mlx", language="vi", word_timestamps=True)`.
- If conversion of PhoWhisper fails for any reason, fall back to `mlx-community/whisper-large-v3-mlx` from the Hugging Face hub so the app still works, and surface a warning in the UI that the fallback model is in use.

## VAD and chunking (optional, on by default)

mlx-whisper has no built-in VAD, so implement it explicitly:

- Use the `silero-vad` pip package to detect speech timestamps on the 16kHz mono WAV.
- Merge speech regions into chunks of roughly 1–5 minutes, always cutting inside silence gaps (never mid-sentence, never a hard 30-second window).
- Transcribe chunks sequentially with mlx-whisper, offsetting each chunk's segment timestamps by the chunk's start time so the final transcript timeline is correct.
- A "Use VAD" checkbox in the UI. When disabled, split only at fixed 10-minute boundaries as a fallback.
- Chunking also drives the progress bar: after each chunk, progress = processed audio seconds / total audio seconds.

## Audio preprocessing

Pipeline runs in this order, using ffmpeg (must be installed, e.g. via Homebrew; check at startup and show a clear error if missing):

1. Convert the uploaded file (m4a/mp3/wav/anything) to 16kHz mono WAV:
   `ffmpeg -i input -ar 16000 -ac 1 -c:a pcm_s16le output.wav`
2. A "Separate vocals (Demucs)" checkbox, off by default. When enabled, run Demucs `htdemucs` with `--two-stems=vocals`. Try `-d mps` (Metal via PyTorch) first and fall back to CPU if MPS fails, since some Demucs ops are not MPS-compatible. Resample the vocals track back to 16kHz mono before transcription. Note in the UI that this step is slow and only worth enabling when the audio has loud background music.
3. Temp files live in a per-job-id directory and get deleted when the job finishes or fails.

## Speaker diarization

- A "Identify speakers" checkbox, on by default. Use `pyannote.audio` with the `pyannote/speaker-diarization-3.1` pipeline.
- Move the pipeline to MPS when available (`pipeline.to(torch.device("mps"))`), with automatic CPU fallback if MPS raises errors.
- The model is gated on Hugging Face: read the token from the `HF_TOKEN` environment variable and explain in the README how to accept the model terms and create a token. If the token is missing, disable the checkbox, show the reason, and keep transcription working normally.
- Merging results: for each Whisper segment, find which speaker has the largest time overlap within the segment's [start, end] range and assign that label (SPEAKER_00, SPEAKER_01...). Let the user rename speakers in the UI (e.g. SPEAKER_00 → "Interviewer").

## Progress

Report percentage by stage, updated continuously, with a text label for the current stage ("Transcribing: 43:12 / 1:58:30"):

- WAV conversion: 0–5%
- Demucs (if enabled): 5–25%
- Transcription: 25–85%, advancing per finished chunk as described above
- Diarization (if enabled): 85–97%
- Merge + export: 97–100%

If a job fails, send the specific error message to the frontend instead of hanging silently.

## Results and export

- Show the transcript as a list of segments: `[hh:mm:ss – hh:mm:ss] Speaker name: text`. Different color per speaker.
- Three download buttons: TXT (with speaker + timestamp), SRT (standard subtitles), JSON (full segments, word timestamps, speakers).
- Keep results in memory keyed by job id so a page reload does not lose them (an in-RAM dict is enough).

## Other requirements

- A complete `requirements.txt` with pinned major versions: mlx-whisper, silero-vad, pyannote.audio, torch (with MPS support), demucs, fastapi, uvicorn, python-multipart.
- A README covering: installing ffmpeg via Homebrew, converting PhoWhisper to MLX, getting the HF token, running the app.
- Only 1 job runs at a time (simple queue), upload limit 2GB.
- Clear module split: `main.py` (FastAPI + routes), `pipeline.py` (chunking + transcription), `diarize.py`, `static/index.html`.

When done, test the upload → transcribe flow yourself with a short generated WAV (use ffmpeg to create a tone plus a silence gap) to confirm the app does not crash, then list what I need to prepare before a real run (model conversion, token, ffmpeg).

---

## Notes on using this prompt

- Rough expectation on an M1 Pro: mlx-whisper with a large model typically runs several times faster than real time, so a 2-hour file should land somewhere around 20–40 minutes for transcription, plus diarization time. Treat this as an estimate, not a promise; test with a 10-minute clip first.
- RAM: PhoWhisper-large in float16 needs about 3–4GB during inference, fine on both 16GB and 32GB M1 Pro configs. Close other heavy apps during a 2-hour run anyway.
- If PhoWhisper-to-MLX conversion turns out troublesome, a second fallback besides whisper-large-v3-mlx is whisper.cpp with Core ML, which also runs well on M1 — but that changes the integration a lot, so only go there if MLX fails.
