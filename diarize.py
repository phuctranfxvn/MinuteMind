"""Speaker diarization with pyannote.audio and Whisper-segment/speaker merging."""

import os
from pathlib import Path
from typing import Dict, List, Optional

PIPELINE_NAME = "pyannote/speaker-diarization-3.1"


def diarization_unavailable_reason() -> Optional[str]:
    """Return None if diarization can run, else a human-readable reason."""
    if not os.environ.get("HF_TOKEN"):
        return (
            "HF_TOKEN environment variable is not set. Accept the model terms at "
            f"https://huggingface.co/{PIPELINE_NAME} and create a token (see README)."
        )
    return None


def diarize(wav_path: Path) -> List[Dict]:
    """Run pyannote diarization, preferring the Metal (MPS) device with automatic
    CPU fallback if MPS raises during inference."""
    import torch
    from pyannote.audio import Pipeline

    token = os.environ["HF_TOKEN"]
    pipeline = Pipeline.from_pretrained(PIPELINE_NAME, use_auth_token=token)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipeline.to(torch.device(device))
    try:
        diarization = pipeline(str(wav_path))
    except Exception:
        if device != "mps":
            raise
        pipeline.to(torch.device("cpu"))
        diarization = pipeline(str(wav_path))

    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    return turns


def assign_speakers(segments: List[Dict], turns: List[Dict]) -> None:
    """For each Whisper segment, assign the speaker label with the largest time
    overlap within the segment's [start, end] range. Mutates segments in place."""
    for seg in segments:
        best_speaker = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg["end"], turn["end"]) - max(seg["start"], turn["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]
        seg["speaker"] = best_speaker or "SPEAKER_00"
