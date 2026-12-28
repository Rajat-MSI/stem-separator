# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for universal Windows ONNX Runtime + DirectML build of Stem Separator."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules
import PyInstaller.building.utils as _pyi_utils
import PyInstaller.archive.writers as _pyi_writers

# Workaround for CPython 3.12.0 code.replace() bug: rewriting co_filename on
# module-level code objects containing PEP 709 inlined comprehensions corrupts
# localsplus handling (causing scipy.stats._distn_infrastructure line 370
# `del obj` to raise NameError and breaking librosa BPM/key/chord detection).
_noop_replace_filename = lambda code_object, filename: code_object
_pyi_utils.replace_filename_in_code_object = _noop_replace_filename
_pyi_writers.replace_filename_in_code_object = _noop_replace_filename

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ONNX_MODELS = ROOT / "models_weights" / "onnx"
ICON_FILE = ROOT / "packaging" / "app_icon.ico"

datas = []
binaries = []
hiddenimports = [
    "soundfile",
    "sounddevice",
    "soxr",
    "pedalboard",
    "onnxruntime",
    "librosa",
    "scipy.ndimage",
    "scipy.signal",
    "scipy.fft",
]

# Bundle exported FP32 HTDemucs ONNX models (2-stem/4-stem + 6-stem)
for name in ("htdemucs.onnx", "htdemucs.json", "htdemucs_6s.onnx", "htdemucs_6s.json"):
    src_file = ONNX_MODELS / name
    if not src_file.is_file():
        raise FileNotFoundError(f"Missing required ONNX model asset: {src_file}")
    datas.append((str(src_file), "models_onnx"))

# Collect runtime data/DLLs for audio, FFmpeg, DirectML, and librosa
for pkg in ("imageio_ffmpeg", "librosa", "soxr", "soundfile", "sounddevice", "onnxruntime"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

hiddenimports += collect_submodules("scipy.special")

# Include bundled _soundfile_data / _sounddevice_data if present
for extra in ("_soundfile_data", "_sounddevice_data"):
    try:
        datas += collect_data_files(extra)
    except Exception:
        pass

excludes = [
    # Heavy ML packages not required when running ONNX Runtime + DirectML
    "torch",
    "torchaudio",
    "torchvision",
    "demucs",
    "faster_whisper",
    "onnx",
    "sympy",
    "mpmath",
    "networkx",
    "Jinja2",
    # Unused PySide6 modules (saves hundreds of MB)
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtXml",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtWebSockets",
    # Dev/server packages
    "pytest",
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
]

a = Analysis(
    [str(SRC / "stem_separator" / "main.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StemSeparator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_FILE) if ICON_FILE.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="StemSeparator",
)
