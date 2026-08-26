"""Audio preprocessing, VAD chunking, and mlx-whisper transcription."""

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from paths import is_frozen, resource_dir

MODEL_PATH = "mlx-community/whisper-large-v3-mlx"

MIN_CHUNK_SECONDS = 60
MAX_CHUNK_SECONDS = 120
FIXED_CHUNK_SECONDS = 180
TEST_CLIP_SECONDS = 60

# Stock phrases Whisper tends to hallucinate on silence/noise/music, inherited
# from YouTube-caption training data. Matched as substrings against the
# lowercased segment text; any hit drops the whole segment.
HALLUCINATION_PATTERNS = [
    "đăng ký kênh",
    "nhớ subscribe",
    "like và subscribe",
    "nhấn chuông thông báo",
    "cảm ơn các bạn đã xem",
    "cảm ơn các bạn đã theo dõi",
    "cảm ơn đã theo dõi",
    "hẹn gặp lại các bạn",
    "hẹn gặp lại trong video",
    "phụ đề bởi",
    "phụ đề được thực hiện bởi",
    "subtitles by",
    "amara.org",
    "thanks for watching",
    "please subscribe",
    "subscribe to my channel",
    "see you in the next video",
]

ProgressCallback = Callable[..., None]  # (pct: float, stage: str, chunks: Optional[List[Dict]] = None)


def fmt_hms(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _ffmpeg_path() -> str:
    if is_frozen():
        return str(resource_dir() / "ffmpeg")
    return "ffmpeg"


def _ffprobe_path() -> str:
    if is_frozen():
        return str(resource_dir() / "ffprobe")
    return "ffprobe"


def check_ffmpeg() -> bool:
    if is_frozen():
        return (resource_dir() / "ffmpeg").exists()
    return shutil.which("ffmpeg") is not None


def get_audio_duration(path: Path) -> float:
    result = subprocess.run(
        [
            _ffprobe_path(), "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"ffprobe failed to read duration of {path}: {result.stderr.strip()}")
    return float(result.stdout.strip())


def convert_to_wav(input_path: Path, output_path: Path, max_seconds: Optional[float] = None) -> None:
    cmd = [_ffmpeg_path(), "-y", "-i", str(input_path)]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(output_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to convert {input_path.name}: {result.stderr.strip()[-2000:]}")


def extract_segment(wav_path: Path, start: float, end: float, out_path: Path) -> None:
    result = subprocess.run(
        [_ffmpeg_path(), "-y", "-i", str(wav_path), "-ss", f"{start}", "-to", f"{end}",
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to extract segment [{start}, {end}]: {result.stderr.strip()[-2000:]}")


def run_demucs(wav_path: Path, out_dir: Path) -> Path:
    """Separate vocals with htdemucs, in-process via demucs.api. Tries the Metal
    (MPS) device first, falls back to CPU if MPS raises (some Demucs ops aren't
    MPS-compatible)."""
    from demucs.api import Separator, save_audio

    out_dir.mkdir(parents=True, exist_ok=True)
    last_error: Optional[str] = None
    for device in ("mps", "cpu"):
        try:
            separator = Separator(model="htdemucs", device=device)
            _, stems = separator.separate_audio_file(wav_path)
            vocals_path = out_dir / "vocals.wav"
            save_audio(stems["vocals"], vocals_path, samplerate=separator.samplerate)
            resampled = out_dir / "vocals_16k.wav"
            convert_to_wav(vocals_path, resampled)
            return resampled
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(f"Demucs failed on both MPS and CPU: {last_error}")


def fixed_chunks(total_duration: float, size: float = FIXED_CHUNK_SECONDS) -> List[Tuple[float, float]]:
    chunks = []
    t = 0.0
    while t < total_duration:
        chunks.append((t, min(t + size, total_duration)))
        t += size
    return chunks or [(0.0, total_duration)]


_VAD_MODEL = None


def _get_vad_model():
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad

        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


def has_speech(wav_path: Path) -> bool:
    """Return True if silero-vad detects any speech in the file. Used to skip
    sending silent live-recording chunks to Whisper, which otherwise tends to
    hallucinate stock phrases on silence/background noise."""
    from silero_vad import get_speech_timestamps, read_audio

    model = _get_vad_model()
    wav = read_audio(str(wav_path), sampling_rate=16000)
    return len(get_speech_timestamps(wav, model, sampling_rate=16000)) > 0


def vad_chunks(wav_path: Path, total_duration: float) -> List[Tuple[float, float]]:
    """Detect speech with silero-vad and merge speech regions into chunks of
    roughly MIN_CHUNK_SECONDS-MAX_CHUNK_SECONDS, always cutting inside a
    silence gap between speech regions rather than mid-sentence."""
    from silero_vad import get_speech_timestamps, read_audio

    model = _get_vad_model()
    wav = read_audio(str(wav_path), sampling_rate=16000)
    speech = get_speech_timestamps(wav, model, sampling_rate=16000, return_seconds=True)

    if not speech:
        return fixed_chunks(total_duration)

    chunks: List[Tuple[float, float]] = []
    chunk_start = 0.0
    last_speech_end = speech[0]["end"]
    for seg in speech:
        seg_start, seg_end = seg["start"], seg["end"]
        if seg_end - chunk_start > MAX_CHUNK_SECONDS and last_speech_end > chunk_start:
            chunks.append((chunk_start, last_speech_end))
            chunk_start = last_speech_end
        last_speech_end = seg_end
    chunks.append((chunk_start, total_duration))

    # Merge a too-short trailing chunk into its predecessor.
    if len(chunks) > 1 and (chunks[-1][1] - chunks[-1][0]) < MIN_CHUNK_SECONDS:
        prev_start, _ = chunks[-2]
        _, last_end = chunks[-1]
        chunks[-2:] = [(prev_start, last_end)]

    return chunks


def filter_hallucinations(segments: List[Dict]) -> Tuple[List[Dict], int]:
    """Drop segments whose text matches a known Whisper hallucination pattern
    (YouTube-caption boilerplate). Returns (kept_segments, removed_count)."""
    kept = []
    removed = 0
    for seg in segments:
        text = seg["text"].strip().lower()
        if any(pattern in text for pattern in HALLUCINATION_PATTERNS):
            removed += 1
        else:
            kept.append(seg)
    return kept, removed


def transcribe_wav_file(wav_path: Path, offset: float = 0.0) -> List[Dict]:
    """Transcribe one self-contained WAV file and shift its segment/word
    timestamps by `offset` seconds. Used both for batch chunks (offset =
    chunk start time) and live-recording chunks (offset = cumulative
    duration of prior chunks)."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        str(wav_path), path_or_hf_repo=MODEL_PATH, language="vi", word_timestamps=True,
        # condition_on_previous_text=False and hallucination_silence_threshold
        # keep a bad guess in one window from seeding/repeating into the next.
        condition_on_previous_text=False,
        hallucination_silence_threshold=2.0,
    )

    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": seg["start"] + offset,
            "end": seg["end"] + offset,
            "text": seg["text"].strip(),
            "words": [
                {"word": w["word"], "start": w["start"] + offset, "end": w["end"] + offset}
                for w in seg.get("words", [])
            ],
        })
    segments, _ = filter_hallucinations(segments)
    return segments


def wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as f:
        return f.getnframes() / float(f.getframerate())


def concat_wavs(paths: List[Path], out_path: Path) -> None:
    """Concatenate WAV files that share the same format (as produced by
    convert_to_wav: 16kHz mono PCM16) into a single WAV file."""
    with wave.open(str(out_path), "wb") as out:
        params = None
        for path in paths:
            with wave.open(str(path), "rb") as f:
                if params is None:
                    params = f.getparams()
                    out.setparams(params)
                out.writeframes(f.readframes(f.getnframes()))


def transcribe_chunks(
    wav_path: Path,
    chunks: List[Tuple[float, float]],
    tmp_dir: Path,
    total_duration: float,
    progress_cb: ProgressCallback,
    base_pct: float = 25.0,
    span_pct: float = 60.0,
) -> Tuple[List[Dict], List[str], str]:
    chunk_states = [
        {"index": i, "start": s, "end": e, "status": "pending"}
        for i, (s, e) in enumerate(chunks)
    ]
    progress_cb(base_pct, f"Split into {len(chunks)} chunk(s)", chunks=chunk_states)

    all_segments: List[Dict] = []
    for i, (start, end) in enumerate(chunks):
        chunk_states[i]["status"] = "processing"
        start_frac = (start / total_duration) if total_duration > 0 else 0.0
        progress_cb(
            base_pct + start_frac * span_pct,
            f"Transcribing chunk {i + 1}/{len(chunks)} ({fmt_hms(start)}-{fmt_hms(end)})",
            chunks=chunk_states,
        )

        chunk_path = tmp_dir / f"chunk_{i:04d}.wav"
        extract_segment(wav_path, start, end, chunk_path)
        all_segments.extend(transcribe_wav_file(chunk_path, offset=start))
        chunk_path.unlink(missing_ok=True)

        chunk_states[i]["status"] = "done"
        end_frac = min(end / total_duration, 1.0) if total_duration > 0 else 1.0
        progress_cb(
            base_pct + end_frac * span_pct,
            f"Transcribing: chunk {i + 1}/{len(chunks)} done ({fmt_hms(end)} / {fmt_hms(total_duration)})",
            chunks=chunk_states,
        )

    return all_segments, [], MODEL_PATH


def process_job(job_dir: Path, input_path: Path, options: Dict, progress_cb: ProgressCallback) -> Dict:
    """Run the full preprocessing -> chunking -> transcription -> diarization
    pipeline for one job. Returns {"segments", "warnings", "model_used"}."""
    warnings: List[str] = []

    if not check_ffmpeg():
        raise RuntimeError("ffmpeg is not installed or not on PATH. Install it with 'brew install ffmpeg'.")

    progress_cb(0, "Converting to WAV")
    wav_path = job_dir / "audio_16k.wav"
    test_mode = bool(options.get("test_first_minute"))
    convert_to_wav(input_path, wav_path, max_seconds=TEST_CLIP_SECONDS if test_mode else None)
    if test_mode:
        warnings.append(f"Test mode: only the first {TEST_CLIP_SECONDS // 60} minute of the file was processed.")
    progress_cb(5, "Converted to WAV")

    transcribe_source = wav_path
    if options.get("separate_vocals"):
        progress_cb(5, "Separating vocals (Demucs)")
        transcribe_source = run_demucs(wav_path, job_dir / "demucs")
        progress_cb(25, "Vocal separation done")
    else:
        progress_cb(25, "Skipping vocal separation")

    total_duration = get_audio_duration(wav_path)

    if options.get("use_vad", True):
        chunks = vad_chunks(transcribe_source, total_duration)
    else:
        chunks = fixed_chunks(total_duration)

    chunk_tmp_dir = job_dir / "chunks"
    chunk_tmp_dir.mkdir(parents=True, exist_ok=True)
    segments, transcribe_warnings, model_used = transcribe_chunks(
        transcribe_source, chunks, chunk_tmp_dir, total_duration, progress_cb,
    )
    warnings.extend(transcribe_warnings)
    progress_cb(85, "Transcription done")

    if options.get("identify_speakers"):
        import diarize as diarize_mod

        reason = diarize_mod.diarization_unavailable_reason()
        if reason:
            warnings.append(f"Speaker identification skipped: {reason}")
        else:
            progress_cb(85, "Identifying speakers")
            try:
                turns = diarize_mod.diarize(wav_path)
                diarize_mod.assign_speakers(segments, turns)
            except Exception as exc:
                warnings.append(f"Speaker identification failed, continuing without it: {exc}")
    progress_cb(97, "Diarization done")

    progress_cb(99, "Finalizing transcript")
    progress_cb(100, "Done")

    return {"segments": segments, "warnings": warnings, "model_used": model_used}
