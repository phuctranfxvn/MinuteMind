# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone MinuteMind.app.

Onedir (not onefile): the ML dependency payload is multi-GB, and onefile
would re-extract it into a temp dir on every launch. Built with:
    pyinstaller desktop.spec --noconfirm
See build_app.sh.
"""

from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = []
binaries = []
hiddenimports = []

# Packages whose native libs / non-.py data files (Metal shaders, ONNX
# models, pipeline configs, ...) PyInstaller's default import scanner won't
# fully discover on its own.
COLLECT_ALL_PACKAGES = [
    "mlx",
    "mlx_metal",
    "mlx_whisper",
    "torch",
    "torchaudio",
    "pyannote.audio",
    "pyannote.core",
    "pyannote.database",
    "pyannote.metrics",
    "pyannote.pipeline",
    "speechbrain",
    "asteroid_filterbanks",
    "pytorch_lightning",
    "lightning",
    "lightning_fabric",
    "lightning_utilities",
    "torch_audiomentations",
    "torch_pitch_shift",
    "torchmetrics",
    "pytorch_metric_learning",
    "omegaconf",
    "demucs",
    "sphn",
    "silero_vad",
    "huggingface_hub",
]

for pkg in COLLECT_ALL_PACKAGES:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# pytorch_lightning resolves strategy/accelerator/plugin classes by string at
# runtime (its plugin registry) - collect_all's static scan can miss those.
hiddenimports += collect_submodules("pytorch_lightning")

# App's own modules and static frontend assets.
datas += [("static", "static"), ("assets/menubar_icon.png", "assets")]
hiddenimports += ["main", "pipeline", "diarize", "paths"]

# Bundle the system ffmpeg/ffprobe; PyInstaller's own dependency walker
# follows their dylib chain (Homebrew libs + system frameworks) and rewrites
# rpaths so the bundle doesn't depend on Homebrew being installed at runtime.
binaries += [
    ("/opt/homebrew/bin/ffmpeg", "."),
    ("/opt/homebrew/bin/ffprobe", "."),
]

a = Analysis(
    ["desktop.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MinuteMind",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="MinuteMind",
)

app = BUNDLE(
    coll,
    name="MinuteMind.app",
    icon="assets/AppIcon.icns",
    bundle_identifier="com.trobz.minutemind",
    info_plist={
        # No NSMicrophoneUsageDescription: the app opens the system browser
        # rather than an embedded window, so mic access (getUserMedia) is
        # requested and granted under the browser's own identity, not ours.
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "14.0",
        "LSApplicationCategoryType": "public.app-category.productivity",
        "CFBundleShortVersionString": "1.0.0",
    },
)
