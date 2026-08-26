"""Frozen (PyInstaller .app) vs dev path resolution.

Dev (`uvicorn main:app --reload` or `python main.py`) keeps today's behavior:
everything lives under the repo root. A frozen build reads bundled static
assets from PyInstaller's extraction dir and writes runtime data (jobs,
recordings, settings) to a per-user Application Support directory instead of
inside the read-only .app bundle.
"""

import sys
from pathlib import Path


def is_frozen() -> bool:
    return getattr(sys, "frozen", False)


def resource_dir() -> Path:
    """Read-only bundled resources (e.g. static/index.html, ffmpeg binary)."""
    if is_frozen():
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).parent


def data_dir() -> Path:
    """Writable per-user app data (jobs/, recordings/, settings.json)."""
    if is_frozen():
        d = Path.home() / "Library" / "Application Support" / "MinuteMind"
        d.mkdir(parents=True, exist_ok=True)
        return d
    return Path(__file__).parent
