# Stem Separator

Free, open-source, 100% offline AI stem separation and music practice desktop application built with Python.

## Features (Target v1.0)
- Multi-format audio/video import (max 8 minutes) normalized to 44.1 kHz stereo WAV
- Offline AI stem separation (`HTDemucs` 4-stem, 6-stem, and 2-stem presets)
- Automatic GPU preference (CUDA / MPS / DirectML) with CPU fallback
- Sample-accurate real-time multi-track mixer (Volume, Mute, Solo, Pan)
- Always-dark minimalistic PySide6 desktop UI
- Local export to WAV, FLAC, MP3, and OGG

## Development Setup
```powershell
.\.venv\Scripts\activate
pip install -e ".[dev]"
```

## Run
```powershell
python -m stem_separator.main
```
