# MinuteMind

Local Vietnamese audio transcription with speaker identification, tuned for
Apple Silicon (M1 Pro). Transcription runs on the Metal GPU via
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
using the `mlx-community/whisper-large-v3-mlx` model (multilingual, works
well for Vietnamese, no conversion step needed); optional vocal separation
(Demucs) and speaker diarization (pyannote.audio) use Apple's MPS backend
via PyTorch, with automatic CPU fallback.

## Quick start

Already installed everything before? This is the whole loop:

```bash
cd /Users/felix/Documents/working/personal/MinuteMind
source venv/bin/activate
export HF_TOKEN=hf_your_token_here   # optional, only needed for speaker identification
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000. Press `Ctrl+C` in the terminal to stop the
server. First time setting up? Follow steps 1-5 below.

## 1. Install ffmpeg

```bash
brew install ffmpeg
```

The app checks for `ffmpeg` on startup and will show an error banner in the
UI (and refuse uploads) if it's missing.

## 2. Set up the Python environment

Requires Python 3.10+.

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Model download (automatic)

No manual step needed: the first transcription job downloads
`mlx-community/whisper-large-v3-mlx` from the Hugging Face hub automatically
(a few GB, cached locally afterward).

`convert_model.py` is still included if you want to switch to a converted
`vinai/PhoWhisper-large` MLX model later — run it and point `MODEL_PATH` in
`pipeline.py` at the resulting directory — but it's not used by default.

## 4. Get a Hugging Face token for speaker diarization (optional)

Speaker identification uses the gated `pyannote/speaker-diarization-3.1`
pipeline. To enable it:

1. Create a Hugging Face account and accept the model terms at
   https://huggingface.co/pyannote/speaker-diarization-3.1 (and, if prompted,
   https://huggingface.co/pyannote/segmentation-3.0).
2. Create an access token at https://huggingface.co/settings/tokens
   (read access is enough).
3. Export it before running the app:

   ```bash
   export HF_TOKEN=hf_your_token_here
   ```

If `HF_TOKEN` is not set, the "Identify speakers" checkbox is disabled in
the UI with an explanation, and transcription still works normally.

## 5. Run the app

```bash
source venv/bin/activate
export HF_TOKEN=hf_your_token_here   # optional, for diarization
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 and upload an audio file (m4a, mp3, wav, ...).
Press `Ctrl+C` in the terminal to stop the server (it's a foreground
process; closing the terminal tab also stops it).

## 6. Using the app

Two modes, switched via the tabs at the top:

**Upload file** — drag in or pick an audio file, then choose options before
pressing "Transcribe":

- **Use VAD (smart chunking)** — on by default. Uses silero-vad to split
  the file into ~60-120s chunks that always cut in a silence gap, instead
  of blind fixed-length chunks. Turn off to force fixed 180s chunks.
- **Separate vocals (Demucs)** — off by default. Runs Demucs to strip
  music/background noise before transcription. Slower, but worth enabling
  for recordings with background music or heavy noise, since that's when
  Whisper hallucinates the most.
- **Identify speakers** — on by default, requires `HF_TOKEN` (step 4).
  Runs pyannote diarization and labels segments `SPEAKER_00`,
  `SPEAKER_01`, etc.; rename speakers from the results view afterward.
- **Test with first 1 minute only** — processes just the first 60s, useful
  for a quick sanity check before committing to a long file.

Progress (current chunk, stage, warnings) streams live while a job runs.

**Live record** — record from the mic in-browser. Speaker identification
runs once on the full recording after you stop (pyannote needs the whole
clip, so it isn't live). "Save recording" keeps the WAV so you can
download it afterward from the results view.

**Results** — once a job finishes, download the transcript as TXT, SRT, or
JSON, and (for live recordings, if saved) the WAV audio.

## Notes

- Only one job runs at a time; uploads are queued.
- Upload limit is 2GB.
- Temp files (converted WAV, chunks, Demucs output) live in a per-job
  directory under `jobs/` and are deleted when the job finishes or fails.
  Results (transcript segments) are kept in memory for the life of the
  server process, so a page reload doesn't lose them, but a server restart
  does.
- Rough throughput on an M1 Pro: mlx-whisper with the large model typically
  runs several times faster than real time, so a 2-hour recording should
  land somewhere around 20-40 minutes for transcription, plus diarization
  time. Test with a short clip first before committing to a long run.

## Before a real run, prepare:

1. **ffmpeg** — run step 1 above; the app won't accept uploads without it.
2. **HF token** — run step 4 above if you want speaker labels.
3. First run will pause briefly to download the transcription model
   (a few GB) — expect a delay on the very first job.
