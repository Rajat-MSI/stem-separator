# Stem Separator

Free, open-source, **100% offline** AI stem separation and music practice desktop application for Windows.

Built with Python, PySide6, and **ONNX Runtime + DirectML**, it accelerates stem separation on **NVIDIA, AMD, and Intel GPUs** out of the box (with automatic CPU fallback) — no Python installation, account, or internet connection required.

---

## Download (Windows x64)

Download the latest ready-to-use build from the **Releases** section on the right sidebar of this repository:

- **`StemSeparator-0.1.0-Setup.exe`** (`274.3 MB`) — Standard Windows installer (no Admin rights required). Adds Start Menu & optional Desktop shortcut, plus an uninstaller.
- **`StemSeparator-0.1.0-win64-portable.zip`** (`365.8 MB`) — Portable version. Extract anywhere and run `StemSeparator.exe`.

> **Everything is bundled offline:** Both FP32 HTDemucs models (`2/4-stem` and `6-stem`), DirectML GPU runtime, FFmpeg, `libsndfile`, and `libportaudio` are included inside the download.

---

## Features

- **100% Offline & Private:** Your audio never leaves your PC. No cloud uploads, no telemetry, no API keys.
- **Universal GPU Acceleration:** Powered by **ONNX Runtime + DirectML** (`DmlExecutionProvider`), supporting NVIDIA, AMD, and Intel DirectX 12 GPUs with automatic CPU fallback.
- **3 Separation Presets:**
  - **2-Stem:** Vocals / Instrumental (`no_vocals`)
  - **4-Stem (default):** Vocals, Drums, Bass, Other
  - **6-Stem:** Vocals, Drums, Bass, Guitar, Piano, Other
- **Studio-Grade Audio Parity:** FP32 HTDemucs ONNX models verified at **106–126 dB SNR** vs. PyTorch.
- **Real-Time Multi-Track Mixer:**
  - Stems sorted in mixing priority order (**Vocals** always on top, then Drums, Bass, Guitar, Piano, Other)
  - Per-stem custom waveforms with click-to-seek
  - Zero-latency **Volume** (`0–150%`), **Pan** (`L100–C–R100`), **Mute (`M`)**, and **Solo (`S`)**
- **Real-Time Practice Tools:**
  - Automatic **BPM**, **Musical Key** (Krumhansl-Kessler 24-key profiles), and **Chord Detection** in a single fast pass
  - Live **Key / Scale transposition** (`-12` to `+12` semitones) with automatic chord transposition
  - Live **Tempo / Speed** slider (`0.50×` to `2.00×`) powered by `pedalboard` (`Rubber Band`)
  - Floating 4-column **Chord Cloud** highlighting the active chord during playback
- **Export & Overwrite Protection:**
  - Export **All Stems**, **Custom Mix** (with current mixer, key & tempo applied), or a **Single Stem**
  - Formats: **MP3 (320 kbps)**, **WAV (16/24-bit)**, **FLAC**, **OGG Vorbis**
  - Built-in conflict prompt (**Replace**, **Save with New Name**, or **Cancel**) when files already exist
  - Low-RAM streaming export pipeline
- **Local Project Library:**
  - SQLite-backed library shown right on the landing screen
  - Reopen previously separated tracks with saved stems, BPM, key, and chords instantly
  - Delete tracks directly from the library
- **Wide Format Support:**
  - Audio: `.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.wma`, `.aiff`, `.aif`, `.opus`
  - Video: `.mp4`, `.mkv`, `.mov` (audio track extracted automatically)
  - Safety limits: 8-minute max duration, 500 MiB max input file size

---

## System Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **GPU (optional, recommended):** Any DirectX 12 GPU (NVIDIA, AMD, or Intel)
- **RAM:** 8 GB recommended (4 GB minimum for shorter tracks)
- **Storage:** ~900 MB for the installed app

---

## Development Setup

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install core + ONNX DirectML + dev dependencies
pip install -e ".[onnx,dev]"
```

Optional extras in `pyproject.toml`:
- `.[onnx]` — Universal DirectML GPU inference (`onnxruntime-directml`)
- `.[onnx-export]` — Tools to export HTDemucs models to ONNX
- `.[ai]` — PyTorch + Demucs fallback/export dependencies
- `.[analysis]` — `librosa` BPM/key/chord detection
- `.[dev]` — `pytest` test suite

### Run From Source

```powershell
python -m stem_separator.main
```

Quick UI preview (loads 6 mock stems immediately without separating a track):

```powershell
python -m stem_separator.main --preview
```

### Run Tests

```powershell
pytest -v
```

---

## Building the Windows EXE, Portable ZIP & Installer

Requires `pyinstaller` in `.venv`, exported ONNX models in `models_weights/onnx/`, and **Inno Setup 6**.

```powershell
# 1. Generate multi-resolution app icon
python packaging/generate_icon.py

# 2. Build standalone executable bundle (dist/StemSeparator/)
pyinstaller --noconfirm --clean packaging/stem_separator.spec

# 3. Compile Windows installer (outputs to D:\stem-separator-installer\)
"C:\Users\<YOU>\AppData\Local\Programs\Inno Setup 6\ISCC.exe" packaging/installer.iss
```

---

## Security & Privacy Notes

- All audio processing, AI separation, analysis, and export run **100% locally**.
- Subprocess FFmpeg calls use `-protocol_whitelist file,pipe`, resolved safe paths, UTF-8 decoding, duration caps, timeouts, and unique temporary files.
- Export paths and user-supplied filenames are sanitized against path traversal and reserved Windows names.
- Project metadata is stored in parameterized SQLite queries (`~/.stem_separator/library.sqlite`).
- Track metadata and filenames are rendered strictly as plain text in the UI.

---

## License

Licensed under the [MIT License](LICENSE) — Copyright (c) 2026 **Rajat Sharma**.

## Author

Made with ♥ for the music inside every track — **[Rajat Sharma](https://www.linkedin.com/in/sharmarajat532/)**
