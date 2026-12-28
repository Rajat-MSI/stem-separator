# Stem Separator — Android & iOS Migration Blueprint

> **Purpose:** Single source of truth for migrating the `stem-separator` desktop application (`src/stem_separator/`, v`0.1.0`) to **native Android + native iOS** with a **shared C++ audio/DSP/inference core**. Every constant, schema, formula, UI token, edge case, and test requirement in this document is grounded directly in the current repository. Items that are not yet decided or not present in the repository are explicitly marked **`TBD`** — **do not invent or assume values for them.**

---

## 1. Locked Migration Decisions

| Decision | Locked Choice |
| --- | --- |
| **Target Architecture** | Native **Android** (Kotlin + Jetpack Compose) + Native **iOS** (Swift + SwiftUI) + shared **C++ core** (`stemcore`) for STFT/iSTFT, ONNX orchestration, mixer, DSP, analysis, waveform peaks, and filename sanitization |
| **Minimum OS Versions** | **Android 8.0+ (`minSdk = 26`)** and **iOS 16.0+** |
| **Model Delivery & Precision** | Slim app binary (no bundled weights). **Download ONNX models on first run** from remote host (e.g., GitHub Releases / CDN) + **plan FP16 quantization** for mobile |
| **Feature Scope** | **Active Desktop UI features only**: 2/4/6-stem separation, real-time mixer, BPM/key/chord analysis, live key & tempo shift, export w/ overwrite conflict resolution, local SQLite library |
| **Codecs & Real-Time DSP** | **Platform-native codecs** (`MediaCodec`/`MediaExtractor` on Android, `AVFoundation` on iOS) + **permissive DSP** (`Signalsmith Stretch` [MIT] or `SoundTouch` [LGPL]) to avoid GPL/FFmpeg App Store issues |
| **Documentation & Testing** | Saved at `docs/MOBILE_MIGRATION.md`; C++ unit tests + native Android/iOS unit & UI tests + **Maestro** cross-platform E2E flows |

### Explicit `TBD` Placeholders (Must Be Supplied Before Implementation)

- `TBD-01`: Android `applicationId` and iOS `Bundle Identifier` (not defined in repo).
- `TBD-02`: Remote base URL for model downloads (e.g., GitHub Releases URL or CDN) and final versioned filenames.
- `TBD-03`: FP16 quantized model artifacts (`htdemucs_fp16.onnx`, `htdemucs_6s_fp16.onnx`), byte sizes, SHA-256 checksums, and minimum acceptable SNR vs. FP32 reference.
- `TBD-04`: Final choice between **`Signalsmith Stretch` (MIT)** and **`SoundTouch` (LGPL)** for live time-stretch & pitch-shift.
- `TBD-05`: Final disposition of formats that platform-native codecs may not handle uniformly across Android/iOS (`.wma`, `.mkv`, `.ogg`/`.opus` on iOS, **MP3 320 kbps encoding** — see Section 4.3).
- `TBD-06`: App Store / Google Play signing certificates, privacy policy URL, and target benchmark device matrix (low/mid/high-tier SoCs for RAM & inference-time budgets).
- `TBD-07`: Exact C++ audio analysis library (e.g., Essentia [check AGPL vs. commercial license!], custom C++ Beat/CQT/HPSS port, or permissive alternative) to replace `librosa` + `scipy` while matching `practice.py` / `extras.py` (see Section 6.4).

---

## 2. Source Repository Inventory & Scope Boundary

### 2.1 Existing Desktop Files Read & Mapped

| Repository File | Purpose | Mobile Status |
| --- | --- | --- |
| `src/stem_separator/config.py` | Constants, limits, extensions, local directory layout | **Port** (constants + sandbox dirs) |
| `src/stem_separator/main.py` | Entry point, bundled model detection, `--preview` flag | **Replace** (native app entry + debug preview fixture) |
| `src/stem_separator/models/presets.py` | `2-stem`, `4-stem`, `6-stem` presets, safe weight rules, ONNX lookup | **Port** |
| `src/stem_separator/core/api.py` | `StemSeparatorService` UI-agnostic facade | **Mirror** as Kotlin/Swift Repository/UseCase layer |
| `src/stem_separator/core/onnx_engine.py` | Pure-NumPy STFT/CaC/iSTFT + ONNX Runtime + overlap-add | **Port to C++ (`stemcore`)** + add disk-streaming |
| `src/stem_separator/core/hardware.py` | Desktop CUDA/MPS/DirectML/CPU detection | **Replace** with mobile ORT EP selection (XNNPACK/CPU/CoreML/NNAPI) |
| `src/stem_separator/core/separator.py` | `StemSeparator` orchestration, cancel, progress, Demucs fallback | **Port orchestration** (ONNX-only; **drop** PyTorch/Demucs CLI) |
| `src/stem_separator/core/onnx_export.py` | PyTorch → FP32 ONNX export + `Split`→`Slice` graph rewrite | **Keep offline** as Python build/quantization tool |
| `src/stem_separator/core/extras.py` | Chord detection (`analyze_track_features`) & `transcribe_vocals` | **Port chord/BPM/key**; **drop `transcribe_vocals`** |
| `src/stem_separator/audio/ingestion.py` | File validation, SHA-256 hash, duration/size limits, normalization | **Replace decoding** with native codecs; **port validation/caching** |
| `src/stem_separator/audio/mixer.py` | `MultiTrackMixer` + producer-consumer `AudioPlayer` | **Port to C++ (`stemcore`)** + Oboe / `AVAudioEngine` I/O |
| `src/stem_separator/audio/practice.py` | Key/chord transpose, Krumhansl-Kessler key detection, BPM/key | **Port transpose + KK key**; **drop unwired helpers** (see 2.2) |
| `src/stem_separator/audio/exporter.py` | Filename sanitization, containment check, streaming export | **Port sanitization + streaming logic**; native encoders |
| `src/stem_separator/storage/library.py` | SQLite `projects` table (WAL, CRUD, JSON states) | **Port schema** (Room/SQLite on Android, GRDB/SQLite on iOS) |
| `src/stem_separator/ui/theme.py` | Dark palette hex tokens + stem accent colors | **Port exact tokens** to Compose Material 3 & SwiftUI |
| `src/stem_separator/ui/widgets.py` | Waveform, StemStrip, Processing, DropZone, Library, Export, Conflict, ChordCloud, Toast, icons | **Rebuild natively** in Compose & SwiftUI (see Section 9) |
| `src/stem_separator/ui/main_window.py` | Full navigation, worker threads, transport, practice bar, export flow, library | **Rebuild natively** (see Section 9) |
| `models_weights/onnx/htdemucs.onnx` | `174,289,606` bytes (FP32, opset 17, 4-stem) | Source for FP16 conversion & remote hosting |
| `models_weights/onnx/htdemucs.json` | `350` bytes (metadata sidecar) | Reuse schema directly |
| `models_weights/onnx/htdemucs_6s.onnx` | `114,585,219` bytes (FP32, opset 17, 6-stem) | Source for FP16 conversion & remote hosting |
| `models_weights/onnx/htdemucs_6s.json` | `382` bytes (metadata sidecar) | Reuse schema directly |
| `packaging/stem_separator.spec` | PyInstaller Windows bundle spec | Desktop only (not migrated) |
| `packaging/installer.iss` | Inno Setup 6 Windows installer | Desktop only (not migrated) |

### 2.2 Explicitly Out of Scope (Present in Repo, NOT Wired into Desktop UI)

Do **not** implement these in the mobile migration unless explicitly requested later:

- `LoopRegion` (`audio/practice.py`) — unit-tested only, no UI controls in `MainWindow`.
- `generate_metronome_click` (`audio/practice.py`) — unit-tested only, no UI controls in `MainWindow`.
- `transcribe_vocals` / `LyricSegment` (`core/extras.py`) — `faster-whisper` stub, excluded from `stem_separator.spec`, no UI.
- `time_stretch_and_pitch_shift` (`pyrubberband`) & `transform_audio_ffmpeg` (`audio/practice.py`) — unused fallbacks; live desktop playback and export use `pedalboard.time_stretch`.
- `LibraryDialog` (`ui/widgets.py`) — legacy modal dialog superseded by inline `LibraryPanel`.
- `DeviceBadge` QSS selector (`ui/theme.py`) — no hardware badge is shown in current `MainWindow`.
- PyTorch / `demucs.separate` subprocess fallback (`core/separator.py`).
- Desktop-only shell chrome: frameless custom title bar, window drag, minimize/close buttons, desktop mouse hover glow/pointer cursors, OS file drag-and-drop.

---

## 3. Target Architecture & Proposed Layout

```mermaid
flowchart TD
    subgraph Android["Android (Kotlin, API 26+)"]
        A_UI["Jetpack Compose UI"]
        A_VM["ViewModels / Repositories"]
        A_SVC["Foreground Service (Separation & Download)"]
        A_IO["MediaExtractor / MediaCodec / SAF / MediaStore"]
        A_AUD["Oboe (C++) Low-Latency Audio Output"]
        A_DB["SQLite / Room (projects table)"]
    end

    subgraph iOS["iOS (Swift, iOS 16+)"]
        I_UI["SwiftUI Views"]
        I_VM["Observable ViewModels / Repositories"]
        I_BG["BGTask / AVAudioSession"]
        I_IO["AVAssetReader / AVAudioFile / DocumentPicker"]
        I_AUD["AVAudioEngine Render Callback"]
        I_DB["SQLite / GRDB (projects table)"]
    end

    subgraph Core["Shared C++ Core (stemcore)"]
        C_STFT["HTDemucs STFT / CaC / iSTFT / Overlap-Add"]
        C_ORT["ONNX Runtime Mobile Session Wrapper"]
        C_MIX["MultiTrackMixer (Lock-Safe, Zero-Alloc)"]
        C_DSP["AudioPlayer Producer-Consumer + DSP Stretch/Pitch"]
        C_ANA["BPM / Krumhansl-Kessler Key / Chord Analyzer"]
        C_WAV["160-bin Waveform Peak Downsampler"]
        C_SEC["Path Sanitizer & Containment Validator"]
    end

    A_UI --> A_VM --> A_SVC
    A_VM --> A_DB
    A_VM --> A_IO
    A_VM -->|"JNI"| Core
    A_AUD --> C_DSP

    I_UI --> I_VM --> I_BG
    I_VM --> I_DB
    I_VM --> I_IO
    I_VM -->|"Obj-C++ Bridge"| Core
    I_AUD --> C_DSP

    C_STFT --> C_ORT
    C_DSP --> C_MIX
```

### Proposed Monorepo Structure

```text
stem-separator-mobile/
├── shared-core/                 # CMake C++17/20 library ("stemcore")
│   ├── include/stemcore/        # Public C/C++ headers (stable ABI for JNI & Obj-C++)
│   ├── src/
│   │   ├── stft.cpp             # Periodic Hann, rfft/irfft, HTDemucs spec/ispec/CaC
│   │   ├── onnx_runner.cpp      # Disk-streamed chunked overlap-add + ORT Mobile wrapper
│   │   ├── mixer.cpp            # MultiTrackMixer + linear-center-unity pan
│   │   ├── player_dsp.cpp       # Producer-consumer DSP queue + Signalsmith/SoundTouch
│   │   ├── analysis.cpp         # BPM, KK 24-key, beat-sync harmonic triad chords, transpose
│   │   ├── waveform.cpp         # 160-bin normalized peak computation
│   │   └── path_sanitize.cpp    # Sanitization & containment rules
│   ├── third_party/             # KissFFT/PocketFFT, Signalsmith or SoundTouch, ORT headers
│   └── tests/                   # Catch2 / GoogleTest unit + golden audio parity tests
├── android/                     # Gradle / Kotlin / Jetpack Compose (minSdk 26)
│   ├── app/src/main/java/.../
│   │   ├── data/                # Room DB, ModelDownloader, MediaCodec ingester/exporter
│   │   ├── service/             # ForegroundService for separation & model downloads
│   │   ├── bridge/              # JNI bindings to stemcore
│   │   └── ui/                  # Compose screens, theme tokens, Canvas waveform
│   ├── app/src/test/            # JVM unit tests
│   └── app/src/androidTest/     # Compose UI & instrumentation tests
├── ios/                         # Xcode / Swift / SwiftUI (iOS 16+)
│   ├── StemSeparator/
│   │   ├── Data/                # SQLite/GRDB, ModelDownloader, AVFoundation ingester/exporter
│   │   ├── Bridge/              # Obj-C++ wrapper around stemcore
│   │   ├── Audio/               # AVAudioSession + AVAudioEngine render node
│   │   └── UI/                  # SwiftUI screens, theme tokens, Canvas waveform
│   ├── StemSeparatorTests/      # XCTest unit tests
│   └── StemSeparatorUITests/    # XCUITest flows
├── maestro/                     # Cross-platform E2E YAML flows + fixture audio
│   ├── flows/
│   └── fixtures/
└── tools/                       # Offline Python scripts (FP16 quantize, golden fixture gen)
```

---

## 4. Exact Constants, Presets & Codec Compatibility Matrix

### 4.1 Application & Audio Constants (`src/stem_separator/config.py`)

| Constant | Exact Value | Notes |
| --- | --- | --- |
| `APP_NAME` | `"Stem Separator"` | Display name |
| `APP_VERSION` | `"0.1.0"` | Initial baseline version |
| `MAX_DURATION_SECONDS` | `480.0` | Strict 8:00 ceiling |
| `MAX_INPUT_FILE_BYTES` | `524288000` (`500 * 1024 * 1024`) | 500 MiB safety cap |
| `INTERNAL_SAMPLE_RATE` | `44100` | Hz (matches HTDemucs models) |
| `INTERNAL_CHANNELS` | `2` | Stereo |
| `INTERNAL_SUBTYPE` | `"PCM_24"` | 24-bit signed PCM WAV cache & stem files |
| `MAX_DECODE_FRAMES` | `int(480.0 * 96000) + 96000` (`46,176,000`) | Header-bomb safety guard |
| `DECODE_DURATION_CAP` | `max_duration_seconds + 1.0` (`481.0`) | Stops decoder just past ceiling |
| `STEM_DISPLAY_ORDER` | `("vocals", "drums", "bass", "guitar", "piano", "other", "no_vocals")` | Sorting priority in mixer (Vocals always top) |

App sandbox subdirectories (mirroring `AppConfig`):
- `cache/` — normalized `<hash16>_44100_2ch.wav` inputs
- `models/onnx/` — downloaded `<model_name>.onnx` + `<model_name>.json`
- `library/` — `<project_dir>/<model_name>/<stem>.wav`
- `exports/` — default staging dir before copying/sharing to user storage (`MediaStore` / Files)
- `library.sqlite` — SQLite project database

### 4.2 Separation Presets (`src/stem_separator/models/presets.py`)

| `key` | `label` | `model_name` | `stems` | `two_stems` | Default? |
| --- | --- | --- | --- | --- | --- |
| `"2-stem"` | `"2-Stem (Vocals / Instrumental)"` | `"htdemucs"` | `("vocals", "no_vocals")` | `"vocals"` | No |
| `"4-stem"` | `"4-Stem (Vocals, Drums, Bass, Other)"` | `"htdemucs"` | `("vocals", "drums", "bass", "other")` | `null` | **Yes** |
| `"6-stem"` | `"6-Stem (Vocals, Drums, Bass, Guitar, Piano, Other)"` | `"htdemucs_6s"` | `("vocals", "drums", "bass", "guitar", "piano", "other")` | `null` | No |

`SAFE_WEIGHT_EXTENSIONS = {".onnx", ".safetensors"}` (reject `.th`, `.pt`, `.pth`, `.ckpt`). Mobile accepts **`.onnx` only** at runtime.

### 4.3 Input / Export Format Parity Matrix (Platform-Native Codecs — Decision A5)

Desktop supports these via `soundfile` + `FFmpeg`. Because mobile avoids bundling GPL FFmpeg, native codec support differs by OS — **verify exact behavior on target `minSdk 26` / `iOS 16+` devices** (`TBD-05`):

#### Input Extensions (`SUPPORTED_EXTENSIONS`)

| Extension | Type | Android (`MediaExtractor`/`MediaCodec`) | iOS (`AVFoundation`) | Migration Note |
| --- | --- | --- | --- | --- |
| `.mp3` | Audio | Supported | Supported | — |
| `.wav` | Audio | Supported (PCM) | Supported (`AVAudioFile`) | — |
| `.flac` | Audio | Supported (API 26+) | Supported (iOS 11+) | — |
| `.m4a`, `.aac` | Audio | Supported | Supported | — |
| `.ogg` | Audio | Vorbis supported | **Not natively supported** | Show clear unsupported error or add permissive `libvorbis`/tremor (`TBD-05`) |
| `.opus` | Audio | API 29+ natively | Limited container support (CAF/WebM, not raw `.opus`) | Gate by OS check or error cleanly (`TBD-05`) |
| `.aiff`, `.aif` | Audio | Not in standard `MediaCodec` | Supported (`AVAudioFile`) | Use lightweight PCM parser on Android (`TBD-05`) |
| `.wma` | Audio | **Not supported natively** | **Not supported natively** | Drop or require explicit decision (`TBD-05`) |
| `.mp4`, `.mov` | Video | Supported (extract audio track) | Supported (`AVAssetReader`) | — |
| `.mkv` | Video | Partial (API/OEM dependent) | **Not supported natively** | Show clear unsupported error unless codec added (`TBD-05`) |

#### Export Formats (`EXPORT_FORMATS`)

| Key | Desktop Label | Extension | Android Native | iOS Native | Migration Note |
| --- | --- | --- | --- | --- | --- |
| `"wav16"` | `"WAV (16-bit)"` | `.wav` | Yes (PCM writer) | Yes (`AVAudioFile`) | Exact parity |
| `"wav24"` | `"WAV (24-bit)"` | `.wav` | Yes (PCM writer) | Yes (`AVAudioFile`) | Exact parity |
| `"flac"` | `"FLAC"` | `.flac` | Yes (`MediaCodec` FLAC) | Yes (`AVAudioFile` FLAC) | Verify 24-bit support on API 26 |
| `"mp3"` | `"MP3 (320 kbps)"` | `.mp3` | **No built-in MP3 encoder** | **No built-in MP3 encoder** | Recommend **AAC/M4A (256–320 kbps)** OR permissive `LAME` (LGPL) — confirm in `TBD-05` |
| `"ogg"` | `"OGG Vorbis"` | `.ogg` | **No built-in Vorbis muxer/encoder** | **No built-in Vorbis encoder** | Recommend **AAC/M4A** or `libvorbis` (BSD) — confirm in `TBD-05` |

---

## 5. Model Assets, Metadata Validation & First-Run Download

### 5.1 Current Exported ONNX Metadata (Verbatim from `models_weights/onnx/`)

`htdemucs.json` (`htdemucs.onnx`: `174,289,606` bytes):
```json
{
  "model_name": "htdemucs",
  "sources": ["drums", "bass", "other", "vocals"],
  "samplerate": 44100,
  "audio_channels": 2,
  "segment": 7.8,
  "nfft": 4096,
  "hop_length": 1024,
  "training_length": 343980,
  "freqs": 2048,
  "spec_frames": 336,
  "cac": true,
  "opset_version": 17,
  "dtype": "float32"
}
```

`htdemucs_6s.json` (`htdemucs_6s.onnx`: `114,585,219` bytes):
```json
{
  "model_name": "htdemucs_6s",
  "sources": ["drums", "bass", "other", "vocals", "guitar", "piano"],
  "samplerate": 44100,
  "audio_channels": 2,
  "segment": 7.8,
  "nfft": 4096,
  "hop_length": 1024,
  "training_length": 343980,
  "freqs": 2048,
  "spec_frames": 336,
  "cac": true,
  "opset_version": 17,
  "dtype": "float32"
}
```

> **Note:** Both exported graphs already had 2-way `Split` nodes rewritten to explicit `Slice` pairs (`onnx_export.py::_rewrite_splits_for_directml`). Keep this rewrite when generating mobile FP16 models, or verify numerical parity per execution provider.

### 5.2 Metadata Validation Rules (`OnnxModelMetadata.from_json`)

Reject any model sidecar JSON failing **any** of these checks:
- Must be a JSON object with non-empty `sources` array.
- `8000 <= samplerate <= 192000`.
- `1 <= audio_channels <= 8`.
- `segment` is finite and `0.0 < segment <= 30.0`.
- `64 <= nfft <= 16384` and `nfft % 2 == 0`.
- `0 < hop_length <= nfft`.
- `0 < training_length <= 44100 * 30`.
- `freqs == nfft / 2` and `spec_frames > 0`.
- Sidecar lookup must reject path traversal (`safe_name == model_name`, no `/`, `\`, or `..`) and require **both** `<model_name>.onnx` and `<model_name>.json`.

### 5.3 FP16 Quantization & Parity Gate (`tools/`)

- Convert FP32 graphs (`models_weights/onnx/*.onnx`) to FP16 using ONNX conversion tooling while keeping I/O tensors (`mix`, `mag`, `x`, `xt`) FP32 if required for STFT/iSTFT accuracy.
- Verify output SNR with `compute_snr_db(fp32_out, fp16_out)` on test clips across all stems. (Desktop FP32 ONNX vs. PyTorch reference is documented in `README.md` as **106–126 dB SNR**; mobile FP16 target threshold is `TBD-03`.)
- Keep `dtype` field in the sidecar JSON updated (e.g., `"float16"`).

### 5.4 First-Run Model Download State Machine

1. **States:** `NOT_DOWNLOADED` → `CHECKING_STORAGE` → `PROMPT_CELLULAR` (if not Wi-Fi and user hasn't allowed) → `DOWNLOADING(bytesDone, bytesTotal)` → `VERIFYING_SHA256` → `READY` | `FAILED(reason)` | `CANCELLED`.
2. **Download Rules:**
   - Download into `<models>/onnx/<model_name>.onnx.part` and `.json.part`.
   - Support HTTP `Range` resume when interrupted.
   - Check free disk space ≥ `2.2 × expected_bytes` before starting.
   - Validate SHA-256 against manifest (`TBD-03`) and run `OnnxModelMetadata` bounds check **before** atomic rename to final filename.
   - Delete `.part` files on hash mismatch or explicit cancel.
   - Android: run inside Foreground Service (`dataSync`) with progress notification & Cancel action.
   - iOS: use `URLSession` background configuration (`waitsForConnectivity = false` or user-controlled).
   - Provide a **Manage Models** action (shows installed model sizes + Delete to free space).
3. **Offline Guarantee:** Once downloaded, **zero network requests** are permitted during ingestion, separation, analysis, playback, or export.
4. **Selection Logic:** Choosing `2-stem` or `4-stem` requires **`htdemucs`**. Choosing `6-stem` requires **`htdemucs_6s`**. Only prompt to download the model needed for the selected preset.

### 5.5 Execution Providers (Mobile Replacement for `hardware.py`)

| Platform | Preferred EP Order | Notes |
| --- | --- | --- |
| **Android** | `CPU/XNNPACK` (baseline) → benchmark `NNAPI` / `QNN` per device → automatic fallback to `CPU` | Always keep `ORT_ENABLE_ALL`; catch EP init/runtime failure and retry on `CPU` (mirrors desktop DirectML→CPU fallback in `separator.py`). |
| **iOS** | Benchmark `CoreML` EP (ANE/GPU) → automatic fallback to `CPU/XNNPACK` | Catch EP failure and retry on `CPU`. Note `CoreML` memory/shape limitations with dynamic ops — verify both models on real hardware. |

---

## 6. Shared C++ Core (`stemcore`) Exact Specifications

### 6.1 HTDemucs STFT, CaC, iSTFT & Overlap-Add (`core/onnx_engine.py`)

All math operates in `float32` (double only for Hann trig table generation):

1. **Periodic Hann window (`n_fft = 4096`):**
   - `win[i] = float32(0.5 - 0.5 * cos(2.0 * pi * i / n_fft))` for `i = 0 .. n_fft - 1`.
2. **Forward STFT (`htdemucs_spec_np`, `n_fft = 4096`, `hop_length = 1024`):**
   - Input `mix`: shape `(1, 2, length)`.
   - `le = ceil(length / hop_length)` (= `336` for `length = 343980`).
   - `pad = (hop_length / 2) * 3` (= `1536`).
   - `right_pad = pad + le * hop_length - length`.
   - Reflect-pad `mix` by `(pad, right_pad)` along time axis.
   - Reflect-pad again by `(n_fft / 2, n_fft / 2)` (= `(2048, 2048)`) for centered STFT.
   - Frame with stride `hop_length`, multiply by `win`, compute `rfft` divided by `sqrt(float(n_fft))`.
   - Output complex shape `(1, 2, n_fft/2 + 1, n_frames)`.
   - Drop Nyquist bin (`[:-1]`) and slice time `[2 : 2 + le]` → `(1, 2, 2048, 336)`.
3. **CaC Packing (`htdemucs_magnitude_np`):**
   - Complex `(B, C, Fq, T)` → real contiguous `float32` `(B, C*2, Fq, T)` with `(real, imag)` stacked immediately after channel axis `C` (`[L_re, L_im, R_re, R_im]`).
4. **ONNX Session Call:**
   - Inputs: `"mix"` `float32[1, 2, 343980]`, `"mag"` `float32[1, 4, 2048, 336]`.
   - Outputs: `"x"` `float32[1, S, 4, 2048, 336]`, `"xt"` `float32[1, S, 2, 343980]` (`S = 4` or `6`).
5. **CaC Unpacking (`htdemucs_mask_cac_np`):**
   - Reshape `(B, S, C*2, Fq, T)` → `(B, S, C, 2, Fq, T)` → complex `re + i*im`.
6. **Inverse STFT (`htdemucs_ispec_np`):**
   - Zero-pad freq by `(0, 1)` (Nyquist zero) and time by `(2, 2)`.
   - `n_frames = frames + 4`, `n_fft = 2 * (freqs + 1) - 2` (`4096`).
   - `irfft` scaled by `sqrt(float(n_fft))`, multiply by `win`.
   - Overlap-add into `out_buf` and accumulate `win * win` into `win_sum`.
   - Slice `[half : half + target_le]` where `half = n_fft / 2`, `target_le = hop_length * ceil(length / hop_length) + 2 * pad`.
   - Divide `out_buf` by `max(win_sum, 1e-11)`.
   - Trim outer pad `[pad : pad + length]` → `(B, S, C, length)`.
7. **Chunk Combination:**
   - `chunk_out = xt + spec_wav` (`float32`).
8. **Overlap-Add Across Track:**
   - `overlap = 0.25`, `transition_power = 1.0`.
   - `seg_len = meta.training_length` (`343980`), `stride = max(1, int((1.0 - overlap) * seg_len))` (`257985`).
   - Triangular weight of length `seg_len`: `[1..half, (seg_len - half)..1]` normalized by max, raised to `transition_power`.
   - For each `offset` in `0, stride, 2*stride, ... < total_len`:
     - Check `cancel_event` → throw/return `CANCELLED`.
     - `chunk_len = min(seg_len, total_len - offset)`.
     - Center slice `[offset - delta/2 : offset - delta/2 + seg_len]` where `delta = seg_len - chunk_len`, zero-padding out-of-bounds edges.
     - Run chunk inference; center-trim `chunk_out` back to `chunk_len`.
     - Accumulate weighted output & `sum_weight`.
     - Emit progress: `5.0%` after model load, `8.0% + 84.0% * ((idx + 1) / total_offsets)` per segment, `95.0%` before saving, `96.0%` before analysis, `100.0%` complete.
   - Divide output by `max(sum_weight, 1e-11)`.
   - If `two_stems == "vocals"`: write `vocals.wav` and `no_vocals.wav = data - vocals`. Otherwise write one WAV per source stem. Clip to `[-1.0, 1.0]`, save as `PCM_24` at `44100 Hz` stereo.
9. **Mobile Streaming Memory Requirement (Critical Delta from Desktop):**
   - Desktop keeps full `mix` + `out` arrays in RAM. For an 8-min track (`480 s × 44100 × 2 ch × 4 B ≈ 169.3 MB` **per stem**), 6 stems + mix + output exceeds **1.3 GB** RAM.
   - On mobile, **stream chunks from the cached WAV file on disk** and write overlap-added slices to temporary float32 accumulator files (or fixed ring buffers flushed per completed `stride` window) so peak separation memory stays bounded to ~1–2 chunks plus model weights.

### 6.2 Sample-Accurate Multi-Track Mixer (`audio/mixer.py`)

- `StemTrackState`:
  - `volume`: default `1.0`, clamped `[0.0, 1.5]` (`0%`–`150%`)
  - `muted`: default `false`
  - `solo`: default `false`
  - `pan`: default `0.0`, clamped `[-1.0, 1.0]` (`L100`–`C`–`R100`)
- `_pan_gains(pan)` (linear-center-unity):
  - `left = (pan > 0.0) ? min(1.0, 1.0 - pan) : 1.0`
  - `right = (pan < 0.0) ? min(1.0, 1.0 + pan) : 1.0`
  - At `pan == 0.0`, `(left, right) == (1.0, 1.0)`.
- Solo precedence: if `any(state.solo)`, render **only** soloed stems (ignoring `muted` on soloed stems); otherwise skip stems where `muted == true` or `volume <= 0.0`.
- `mix_block_into(start_frame, num_frames, out)` writes directly into caller buffer (zero heap allocation in audio callback), zero-pads past any stem's end frame.
- `num_frames = max(stem.frames)`. Note: for mobile low-RAM playback of 6 × 8-min stems, consider disk-streamed ring readers instead of holding all raw float32 stems resident in RAM.

### 6.3 Real-Time Producer-Consumer DSP Playback (`audio/mixer.py::AudioPlayer`)

- Constants:
  - `block_size = 2048` (adjust to native hardware burst size if lower latency needed on Oboe/AVAudioEngine)
  - `OUT_CHUNK_SECONDS = 0.45`
  - `TARGET_BUFFER_SECONDS = 0.65`
  - `CONTEXT_PAD_SECONDS = 0.06`
  - `CROSSFADE_SECONDS = 0.02`
  - `tempo_rate` clamped `[0.5, 2.0]` (UI slider integer `50..200`, divided by `100.0`, rounded to 2 decimals)
  - `pitch_semitones` clamped `[-12, 12]` integer
- Bypass condition: `abs(rate - 1.0) < 1e-4 && semitones == 0`.
- **Bypass Mode:** Mix directly inside the real-time audio callback (zero queue lag for Volume/Pan/Mute/Solo).
- **Active DSP Mode:** Background producer thread renders `0.45s` chunks with `0.06s` context pad on both sides via permissive DSP engine (`Signalsmith Stretch` MIT or `SoundTouch` LGPL — `TBD-04`), trims pads to exact expected length, extracts a time-aligned `0.02s` post-end `overlap_tail` for click-free linear crossfade into the next chunk.
- **State Transitions (Generation Counter):**
  - Any `seek`, `tempo_rate`, or `pitch_semitones` change increments `_generation`. Stale background renders are discarded.
  - Bypass → DSP: real-time callback keeps mixing live bypass audio while the first DSP chunk renders (anchor lookahead `0.15s`), preventing silence gaps.
  - DSP → DSP change: anchor lookahead `0.20s`, crossfade from `_last_tail`.
  - DSP → Bypass: emit a single `0.02s` crossfaded handoff slice from `_last_tail` into live bypass.
  - Clip final callback output to `[-1.0, 1.0]`.
  - EOF: once `_eof_queued && queue.empty()`, clamp `_frame_pos = num_frames` and set `_playing = false`.
  - Calling `play()` when `_frame_pos >= num_frames` resets to `0.0`.
  - Calling `stop()` resets `_frame_pos = 0.0`, clears queue, stops audio stream, joins DSP thread (`<= 1.5s`).

### 6.4 Music Intelligence: BPM, Key & Chords (`audio/practice.py`, `core/extras.py`)

Exact algorithms & constants (replace `librosa`/`scipy` per `TBD-07`):

- `NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")`.
- `_ENHARMONIC_TO_SHARP`: `Db->C#`, `Eb->D#`, `Gb->F#`, `Ab->G#`, `Bb->A#`.
- `transpose_key_label(key, semitones)`: split first space; normalize root; shift `(idx + semitones) mod 12`; preserve suffix (`"major"`/`"minor"`).
- `transpose_chord_label(chord, semitones)`: if `semitones == 0`, return unchanged; extract 2-char root if char 1 is `#`/`b`, else 1-char root; normalize via enharmonic map; shift mod 12; preserve suffix (e.g., `"m"`).
- **Krumhansl-Kessler profiles:**
  - Major: `[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]`
  - Minor: `[6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]`
  - Roll each profile by `root = 0..11`; compute Pearson correlation with mean 12-bin chroma; pick highest score. Flat/invalid fallback (`std <= 1e-8` or shape != 12): `"C major"`.
- **Single-pass feature extraction (`analyze_track_features`):**
  1. Decode mono at `22050 Hz`.
  2. Full-mix beat tracking → `(bpm rounded to 1 decimal, beat_frames)`.
  3. Harmonic separation (HPSS) → CQT chroma `(12, n_frames)`.
  4. Key = `estimate_key_from_chroma(mean(chroma, axis=1))`.
  5. Temporal median filter across time `(1, 9)` on chroma.
  6. Segment boundaries: `[0, valid_beat_frames, n_frames]` if `>= 2` beats; else fixed `hop_seconds = 1.0` windows.
  7. Round boundary timestamps to `2` decimals.
  8. Build 24 unit-norm triad templates: major `[r, r+4, r+7]` (`"<NOTE>"`), minor `[r, r+3, r+7]` (`"<NOTE>m"`).
  9. Diatonic prior = `1.08` for the 6 primary triads of the detected key, else `1.0`:
     - Major: `I (0,""), ii (2,"m"), iii (4,"m"), IV (5,""), V (7,""), vi (9,"m")`.
     - Minor: `i (0,"m"), III (3,""), iv (5,"m"), v (7,"m"), VI (8,""), VII (10,"")`.
  10. Per segment: average chroma, skip if norm `<= 1e-6`, score `(templates @ normalized_vec) * prior`, pick argmax.
  11. Merge consecutive identical chords; merge segments shorter than **`0.6 s`** into their predecessor (and re-merge identical neighbors).
- **Graceful Degradation:** If analysis fails, leave BPM/Key/Chords as placeholders (`—`) without failing stem separation.

### 6.5 Waveform Peak Downsampling (`ui/widgets.py::compute_waveform_peaks`)

- Downsample audio into **`160`** bins (`num_bins = 160`).
- Convert stereo to mono via `abs(mean(L, R))`.
- Partition with linear edges `[0..len(mono)]`; take `max` per bin.
- Divide by global max if `global_max > 1e-6`. Empty audio returns 160 zeros.

### 6.6 Filename Sanitization & Path Containment (`audio/exporter.py`)

- Regex strip: `[<>:"/\\|?*\x00-\x1f]`.
- Remove all `".."`.
- Trim leading/trailing spaces and dots, then strip leading `"-"`.
- If empty → return fallback (`"track"` or `"stem"`).
- Prefix `"_"` if uppercase stem before first `"."` is in Windows reserved set (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`) — keeps synced/exported filenames portable across OSes.
- Truncate to **120 chars**.
- `resolve_safe_child_path(base_dir, child_name, fallback)`: canonicalize both paths; reject if child is not strictly inside `base_dir` (`!child.startsWith(base + sep)` or `child == base`).

### 6.7 Streaming Export Engine (`audio/exporter.py`)

- Block size (bypass): `_EXPORT_BLOCK_FRAMES = 65536`.
- DSP chunk size: `max(65536, round(4.0 * sr))`, pad size `round(0.08 * sr)`.
- Clip all exported samples to `[-1.0, 1.0]`.
- On any write failure, **delete the partial output file** before re-throwing.
- Modes:
  - `"all"`: export each stem file to `<out_dir>/<safe_title>/<safe_stem>.<ext>`.
  - `"mix"`: stream-render current mixer state (Volume/Pan/Mute/Solo) + `rate` + `semitones` (when `abs(rate - 1.0) > 1e-4 || semitones != 0`) to `<safe_title>_mix.<ext>`.
  - `"single"`: export chosen isolated stem to `<safe_title>_<safe_stem>.<ext>`.
- Conflict check loop: check target file(s) existence before starting; if any exist, present Conflict dialog (**Replace**, **Save with New Name**, **Cancel**). Rename re-sanitizes and re-checks until no conflict or user cancels.

---

## 7. Audio Ingestion, Platform Storage & Background Execution

### 7.1 Ingestion Pipeline (Replacing `audio/ingestion.py`)

1. Pick file via Android **SAF (`ACTION_OPEN_DOCUMENT`)** or iOS **`UIDocumentPickerViewController`** (security-scoped resource).
2. Validate extension in `SUPPORTED_EXTENSIONS` (per matrix in Section 4.3) and byte size `<= 500 MiB`.
3. Probe duration prior to decoding when metadata allows; reject if non-finite or `> 480.0s`.
4. Compute **SHA-256 hash truncated to first 16 lowercase hex chars** of source stream/file.
5. Cache path: `<cache>/<hash16>_44100_2ch.wav`. If cached file exists and duration is valid (`<= 480.0s`), reuse immediately.
6. Decode audio (or extract audio track from video) into `<hash16>_44100_2ch.tmp.wav` using `MediaExtractor`/`MediaCodec` (Android) or `AVAssetReader`/`AVAudioFile` (iOS), resample to `44100 Hz`, normalize mono→stereo duplicate or `>2ch`→first 2 channels, write `PCM_24` WAV.
   - Enforce decode duration cap (`481.0s`), frame guard (`MAX_DECODE_FRAMES`), and `120s` timeout.
7. Verify final decoded duration is finite and `<= 480.0s`; atomically move `.tmp.wav` → `.wav`. Delete `.tmp.wav` on any error.
8. Extract embedded cover art bytes + `title`, `artist`, `album` tags asynchronously with an LRU in-memory cache (`max 32 entries`, keyed by resolved URI + size + mtime).

### 7.2 Platform Lifecycle & Background Execution

- **Android (API 26–35+):**
  - Run separation inside a **Foreground Service** with persistent progress notification (`%` + Cancel action button). Declare appropriate `foregroundServiceType` for Android 14/15 (`mediaProcessing` / `dataSync` per SDK target policy).
  - Request `POST_NOTIFICATIONS` permission on API 33+.
  - Save exports via **MediaStore** (`Music/StemSeparator/<title>/`) or user-chosen SAF directory (`ACTION_OPEN_DOCUMENT_TREE`).
  - Handle `AudioManager` audio focus loss (pause on phone call/other app focus) and `ACTION_AUDIO_BECOMING_NOISY` (pause on headphone disconnect).
- **iOS (16+):**
  - Configure `AVAudioSession` category `.playback` (handle interruption notifications & route change `.oldDeviceUnavailable` → pause).
  - Use `UIApplication.beginBackgroundTask` / `BGProcessingTask` as appropriate; clearly notify user if OS threatens to suspend long CPU separations while backgrounded.
  - Export via `Files` (`UIDocumentPickerViewController` export/move) or `UIActivityViewController` share sheet.
  - Stop accessing security-scoped URLs cleanly in `defer` after copying/caching.

---

## 8. Local SQLite Schema & Persistence (`storage/library.py`)

Exact table schema (preserve column names & types):

```sql
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    stem_dir TEXT NOT NULL,
    preset_key TEXT NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    bpm REAL,
    musical_key TEXT,
    mixer_state_json TEXT NOT NULL DEFAULT '{}',
    loop_state_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
```

- Pragmas: `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`.
- List query order: `ORDER BY id DESC`.
- `mixer_state_json` payload written after separation:
  ```json
  {
    "chords": [
      { "start_seconds": 0.0, "end_seconds": 4.0, "chord": "Am" }
    ]
  }
  ```
- **Mobile Storage Path Rule:** Store paths **relative to app sandbox root** (`library/...`) rather than absolute paths, so records remain valid across iOS container UUID changes on app updates. Handle missing `source_path` gracefully (stems still open from `stem_dir`; album art falls back to app badge).
- **Deletion:** When deleting a project in the Library, delete its SQLite row **and** reclaim its `stem_dir` files on disk (improvement over desktop for mobile storage hygiene).

---

## 9. UI/UX Specification, Design Tokens & Test IDs

### 9.1 Exact Dark Theme Tokens (`ui/theme.py`)

| Token | Hex | Usage |
| --- | --- | --- |
| `bg_root` | `#0d0f12` | App background |
| `bg_surface` | `#14181e` | Cards / sheets / chord cloud / toast |
| `bg_elevated` | `#1b2029` | Inactive chips / elevated surfaces |
| `button_bg` | `#181c23` | Standard flat buttons & library rows |
| `border` | `#262c36` | Dividers, modal borders, slider grooves |
| `border_hover` | `#3a4454` | Subtle separators |
| `text_primary` | `#e8ecf2` (`#eef1f6` titles) | Primary text |
| `text_secondary` | `#8c96a6` | Subtitles / metadata / muted labels |
| `accent` | `#6c8cff` | Active chord chip, active export mode border, progress gradient start |
| `accent_secondary` | `#a78bfa` | Progress gradient mid, Chords button text, % readout |
| `success` | `#3ddc97` | Toast title |
| `warning` | `#f5b041` | Solo (`S`) active button |
| `danger` | `#ef5350` (`#d9434e` primary danger btn) | Mute (`M`) active, Delete, Cancel Export, Replace |

**Stem Colors (`STEM_COLORS`):**

| Stem | Hex | Icon Concept (Vector) |
| --- | --- | --- |
| `vocals` | `#f472b6` | Microphone capsule + stand |
| `no_vocals` | `#60a5fa` | Beamed music note |
| `drums` | `#fb923c` | Drum circle + crossed sticks |
| `bass` | `#34d399` | Concentric speaker cone |
| `guitar` | `#a78bfa` | Guitar body + neck |
| `piano` | `#facc15` | Piano keys |
| `other` | `#94a3b8` | Beamed music note |

Always-dark theme (ignore light system mode). Render all user/track titles and metadata strictly as **plain text** (no rich-text/HTML parsing). App icon badge: rounded obsidian-indigo `#171c2b` with 6 centered `#829eff` equalizer bars (`[16, 30, 42, 26, 36, 20]` scaled from `76px`).

### 9.2 Mobile Screen Flows & Standardized Test IDs

Apply these exact identifiers as **`testTag`** (Compose) and **`accessibilityIdentifier`** (SwiftUI) so Maestro flows and native UI tests share one contract:

| Screen | Key Elements & Behavior | Test ID |
| --- | --- | --- |
| **1. Landing & Library** | Import button/tap area (`"Select Audio or Video"` / badge icon with radial glow); inline library list of saved tracks (title, `<preset> • <BPM> BPM • <Key> • <mm:ss>`, tap to open, trash icon to delete); empty text `"No saved tracks yet."`; footer credit `"Made with ♥ for the music inside every track • © 2026 Rajat Sharma"` (link to LinkedIn). Responsive: stacked portrait / 2-column tablet landscape. | `landing_import_btn`, `library_empty_label`, `library_list`, `library_item_<idx>`, `library_delete_<idx>`, `manage_models_btn` |
| **2. Model Download Modal** | Triggered if preset's model missing. Shows model name (`htdemucs` / `htdemucs_6s`), download size, Wi-Fi notice, Download / Cancel / Retry buttons, linear progress bar, SHA-256 verification status. | `model_dl_dialog`, `model_dl_start_btn`, `model_dl_cancel_btn`, `model_dl_progress`, `model_dl_retry_btn` |
| **3. Pre-Separation Ready** | `New Track` back button; glow album art (`148dp/pt`, fallback app badge); plain-text filename; Preset selector (`2-stem`, `4-stem` default, `6-stem`); `Separate Stems` button. | `ready_back_btn`, `ready_title`, `preset_picker`, `preset_option_2-stem`, `preset_option_4-stem`, `preset_option_6-stem`, `separate_btn` |
| **4. Processing / Exporting** | Animated **56-bar gradient waveform fill** (`#6c8cff → #a78bfa → #f472b6`); `%` readout (`#a78bfa`); rotating non-repeating stage messages (`3.2s` interval, exact strings in Section 9.3); **visible `Cancel` button** during separation (critical mobile UX upgrade). | `processing_title`, `processing_percent`, `processing_message`, `processing_cancel_btn` |
| **5. Mixer & Practice** | Header: album art + plain-text title + metadata + `Export` + `New Track`. Transport: Play/Pause, Stop, `mm:ss / mm:ss`, seek slider (`0..1000`). Practice bar (horizontally scrollable on narrow phones): `Key: <key>` + `−` / `<±N st>` / `+` / Reset (`[-12..+12]`), `Tempo: <bpm> BPM` + slider (`50..200`, `0.50×..2.00×`) + Reset, `Chords: <active>` opening **Chord Cloud** bottom sheet/popover (4-column grid of unique chords, active highlighted `#6c8cff`). Scrollable Stem Strips sorted by `STEM_DISPLAY_ORDER`: `4dp` color bar, vector icon, title, **160-bin seekable waveform** (dim alpha `75/255`, played full color, `2dp` `#e8ecf2` playhead), `M` toggle (`#ef5350`), `S` toggle (`#f5b041`), `Vol` (`0–150%`), `Pan` (`L100–C–R100`). | `mixer_title`, `mixer_export_btn`, `mixer_new_track_btn`, `transport_play_btn`, `transport_stop_btn`, `transport_time`, `transport_seek_slider`, `practice_key_label`, `practice_key_down_btn`, `practice_key_up_btn`, `practice_key_reset_btn`, `practice_key_shift`, `practice_tempo_label`, `practice_tempo_slider`, `practice_tempo_rate`, `practice_tempo_reset_btn`, `practice_chords_btn`, `chord_cloud_panel`, `chord_chip_<label>`, `stem_strip_<name>`, `stem_waveform_<name>`, `stem_mute_<name>`, `stem_solo_<name>`, `stem_vol_<name>`, `stem_pan_<name>` |
| **6. Export Sheet** | 3 mode cards: **All Stems**, **Custom Mix**, **Single Stem** (reveals stem picker only when Single selected); Format selector (per Section 4.3); Output Folder / Destination selector; `Cancel Export` & `Export`. | `export_sheet`, `export_mode_all`, `export_mode_mix`, `export_mode_single`, `export_stem_picker`, `export_format_picker`, `export_cancel_btn`, `export_confirm_btn` |
| **7. Export Conflict Dialog** | Title `"File already exists"`, preview up to 4 filenames (`(+N more)`), name input prefilled with `<name>_copy`, buttons: `Cancel`, `Replace`, `Save with New Name`. | `conflict_dialog`, `conflict_name_input`, `conflict_cancel_btn`, `conflict_replace_btn`, `conflict_rename_btn` |
| **8. Toast Notification** | Title `"Fresh off the studio desk!"` (`#3ddc97`), plain-text body, auto-dismiss `7000 ms`, tap to dismiss. | `toast_banner`, `toast_title`, `toast_body` |

### 9.3 Exact Rotating Progress Messages (`ProcessingWidget.STAGE_MESSAGES` & `MainWindow._EXPORT_MESSAGES`)

- **Prep:** `"Warming up the studio desk..."`, `"Reading your track's DNA..."`, `"Tuning the sample clock for precision..."`, `"Checking audio headroom and balance..."`
- **Model:** `"Waking up the neural audio engine..."`, `"Loading studio separation models..."`, `"Calibrating frequency filters..."`, `"Preparing the acoustic microscope..."`
- **Separate:** `"Listening to every frequency layer..."`, `"Peeling vocals away from the instruments..."`, `"Carving out crisp drums and percussion..."`, `"Sculpting the low-end bassline..."`, `"Untangling melodies and harmonies..."`, `"Separating room ambience from the lead..."`, `"Isolating transients and fine details..."`, `"Balancing stereo width across stems..."`, `"Keeping every note in phase alignment..."`, `"Polishing your individual tracks..."`, `"Refining vocal clarity and edges..."`, `"Giving every instrument its own space..."`
- **Finalize:** `"Writing clean studio-grade stem files..."`, `"Double-checking sync across all stems..."`, `"Wrapping up your final mix..."`, `"Almost ready — setting up your mixer..."`
- **Export:** `"Mixing down your studio master..."`, `"Preserving crisp transients and clarity..."`, `"Encoding high-fidelity audio..."`, `"Polishing final output levels..."`, `"Almost ready to save to disk..."`

### 9.4 Debug / CI Preview Fixture (Parity with Desktop `--preview`)

Provide a debug-only launch flag/intent extra (`--preview` / `launchArg`) that skips model download & AI inference and populates the Mixer directly with desktop's exact mock data:
- Title `"Midnight Echoes"`, metadata `"Sample Artist • Studio Session • 04:18"`, 6-stem mock waveforms (`rng(42)`, 160 bins), playhead `0.28` (`01:12 / 04:18`), key `"A minor"`, BPM `120.0`, chords `[Am 0–4s, F 4–8s, C 8–12s, G 12–16s]`.
- Must be **disabled / stripped in release builds**.

---

## 10. Security & Privacy Checklist

1. **Offline processing:** Audio never leaves the device. Zero analytics/telemetry SDKs. Only network call is explicit model download.
2. **Input validation:** Reject unsupported extensions, files `> 500 MiB`, durations non-finite or `> 480.0s`, frame counts `> MAX_DECODE_FRAMES`, null bytes in paths, and leading `-`.
3. **Path containment:** Sanitize every stem name, track title, and user-entered conflict rename (`sanitize_filename_component`) and verify containment inside target export/library directory.
4. **Safe weights only:** Reject pickle formats (`.pt/.pth/.th/.ckpt`); validate `.onnx` SHA-256 checksum & `OnnxModelMetadata` bounds before moving `.part` file.
5. **No HTML/rich-text injection:** Track title, artist, album, filenames, toast body, and conflict preview render strictly as plain text.
6. **Parameterized SQL:** All Room/SQLite/GRDB queries use bound parameters only.
7. **Cleanup on failure/cancel:** Delete `.tmp.wav`, `.part`, and partial export files on errors, timeouts (`120s` decode/encode), or cancellations.
8. **URI scheme restriction:** Accept only `file://` (within sandbox), Android `content://` (SAF), and iOS security-scoped file URLs — never remote URLs.
9. **Busy guard:** Block new track imports while separation or export is active.

---

## 11. Complete Testing Scenarios & Parity Matrix

### 11.1 1-to-1 Port of Existing Desktop Test Suite (`tests/*.py`)

| Desktop Test File | Test Case | Mobile Layer | Assertion / Acceptance |
| --- | --- | --- | --- |
| `test_ingestion.py` | `test_validate_source_file_missing` | Android/iOS Unit | Throws clean file-not-found error |
| `test_ingestion.py` | `test_validate_source_file_unsupported_extension` | Android/iOS Unit | Rejects `.txt` / unsupported ext |
| `test_ingestion.py` | `test_validate_source_file_accepts_supported_wav` | Android/iOS Unit | Accepts valid `.wav` |
| `test_ingestion.py` | `test_duration_limit_exceeded_message` | Android/iOS Unit | `500s` vs `480s` includes `"8:20"` and `"8:00"` |
| `test_ingestion.py` | `test_ensure_stereo_and_resample_mono_to_stereo` | `stemcore` / Native | `22050 Hz` mono `1000` frames → `44100 Hz` stereo `(2000, 2)` `L==R` |
| `test_ingestion.py` | `test_app_config_ensure_directories` | Android/iOS Unit | Creates `cache`, `models`, `library`, `exports` |
| `test_onnx_backend.py` | `test_directml_hardware_detection_and_segment` | Native EP Tests | Preferred EP selected; fallback flag forces CPU |
| `test_onnx_backend.py` | `test_detect_falls_back_to_directml_when_cuda_absent` | Native EP Tests | Runtime EP error retries on CPU cleanly |
| `test_onnx_backend.py` | `test_find_onnx_model_requires_both_files_and_blocks_traversal` | `stemcore` C++ | Requires `.onnx` + `.json`; rejects `../` and `..\..\` |
| `test_onnx_backend.py` | `test_numpy_stft_istft_roundtrip_and_cac_conversion` | `stemcore` C++ | `n_fft=4096, hop=1024, len=44100` → CaC exact; interior `[2048:-2048]` SNR **> 90 dB** |
| `test_onnx_backend.py` | `test_separator_routes_onnx_with_dml_to_cpu_fallback` | Native + C++ | Primary EP failure retries CPU and writes all 4 stems |
| `test_onnx_backend.py` | `test_separator_force_onnx_missing_model_raises` | Native + C++ | Clean error if `.onnx` missing |
| `test_onnx_backend.py` | `test_onnx_cancellation_raises_cleanly` | `stemcore` C++ | Pre-set cancel flag aborts before running chunk |
| `test_onnx_backend.py` | `test_onnx_metadata_rejects_invalid_bounds` | `stemcore` C++ | All 9 invalid cases rejected (`hop=0`, `ch=32`, `nfft=4095`, `len=60s`, empty sources, `sr=100`, `freqs=1024`, `frames=0`, `seg=-1`) |
| `test_onnx_backend.py` | `test_real_htdemucs_onnx_metadata_and_directml_available` | Integration | Validates real `htdemucs.json` & ORT Mobile EP |
| `test_performance.py` | `test_mix_block_into_matches_mix_block_and_reuses_buffer` | `stemcore` C++ | Zero extra alloc; bit-equal output |
| `test_performance.py` | `test_bypass_mixer_controls_take_effect_on_next_callback` | `stemcore` C++ | Mute, volume, pan, solo reflect on very next `2048`-frame block |
| `test_performance.py` | `test_bypass_to_dsp_to_bypass_has_no_silence_gap` | `stemcore` C++ | Transition bypass→DSP→bypass stays non-zero & finite |
| `test_performance.py` | `test_analyze_track_features_runs_single_librosa_pass` | `stemcore` C++ | Single audio decode pass; A-minor triad returns key containing `"A"` & `>= 1` chord |
| `test_performance.py` | `test_export_mixer_streaming_bypass_and_dsp` | `stemcore` + Native | Bypass `atol=1e-3`; `1.25x / +2 st` length within `±256` frames |
| `test_performance.py` | `test_soxr_resampling_exact_length_and_stereo` | Native Resampler | `48000→44100` exact rounded length, stereo `L==R` |
| `test_performance.py` | `test_separator_throttles_progress_and_parses_tqdm` | Native Service | Progress events throttled smoothly (`>= 150 ms` or `+1%`) |
| `test_performance.py` | `test_library_reuses_connection_and_closes_cleanly` | Android/iOS DB | Single DB connection reused & closed cleanly |
| `test_performance.py` | `test_ui_offscreen_smoke_preview_and_caches` | Compose / XCUITest | Preview loads 6 stems, timer off when paused, cached waveform/chips, conflict dialog 3 outcomes, plain-text labels, busy blocks import |
| `test_performance.py` | `test_stem_display_order_prioritizes_vocals_first` | `stemcore` / Native | Exact order: `vocals, drums, bass, guitar, piano, other` |
| `test_performance.py` | `test_export_all_stems_cleans_up_partial_file_on_failure` | Native Export | Disk-full mock deletes partial stem file |
| `test_security.py` | `test_sanitize_filename_blocks_traversal_and_reserved_names` | `stemcore` C++ | Traversal, `CON/nul.mp3/COM1`, `...`, `-option`, `\x00` all sanitized |
| `test_security.py` | `test_resolve_safe_child_path_stays_inside_base` | `stemcore` C++ | All malicious inputs remain strictly inside `base` |
| `test_security.py` | `test_export_all_stems_sanitizes_traversal_stem_keys` | Native Export | `..\..\evil` stays inside `out_dir` |
| `test_security.py` | `test_validate_safe_media_path_rejects_null_byte` | `stemcore` C++ | Rejects `\x00` |
| `test_security.py` | `test_validate_source_file_enforces_size_limit` | Native Unit | Rejects file > configured max bytes |
| `test_security.py` | `test_ffmpeg_decode_uses_protocol_whitelist_duration_cap_and_timeout` | Native Unit (Adapted) | Verify platform decoder rejects non-local URIs, enforces `481.0s` cap & `120s` timeout |
| `test_security.py` | `test_ffmpeg_decode_timeout_raises_clean_error` | Native Unit | Simulated timeout aborts cleanly & deletes `.tmp.wav` |
| `test_security.py` | `test_mp3_export_uses_unique_temp_file_utf8_whitelist_and_timeout` | Native Export (Adapted) | Unique temp file, cleaned up on completion/timeout |
| `test_security.py` | `test_mp3_export_timeout_cleans_up_and_raises` | Native Export | No orphan temp files remain |
| `test_security.py` | `test_probe_duration_rejects_non_finite_values` | Native Unit | `NaN` / `Inf` duration rejected |
| `test_security.py` | `test_safe_weight_format_and_filtering` | `stemcore` / Native | `.onnx` allowed; `.pt/.pth/.th/.ckpt` rejected |
| `test_security.py` | `test_separator_hf_hub_cache_defaults_to_config_models_dir` | Native | Model dir strictly inside app sandbox `models/` |
| `test_stage2.py` | `test_presets_have_expected_stems` | `stemcore` / Native | Default `4-stem`, 3 presets, unknown preset throws |
| `test_stage2.py` | `test_list_local_weights_filters_extensions` | Native | Filters by allowed extensions |
| `test_stage2.py` | `test_separator_raises_when_input_missing` | Native | Missing WAV returns clean error |
| `test_stage3.py` | `test_default_mix_reproduces_sum_exactly` | `stemcore` C++ | `0.25 + 0.15 == 0.40` (`atol=1e-6`) |
| `test_stage3.py` | `test_volume_clamping_and_gain` | `stemcore` C++ | Clamped `[0.0, 1.5]` |
| `test_stage3.py` | `test_mute_and_solo_precedence` | `stemcore` C++ | Solo overrides mute on soloed stem & silences others |
| `test_stage3.py` | `test_stereo_panning` | `stemcore` C++ | `-1.0` → `(1,0)`, `+1.0` → `(0,1)` |
| `test_stage3.py` | `test_mix_block_pads_past_end` | `stemcore` C++ | Trailing frames zero-padded |
| `test_stage3.py` | `test_load_stem_file_wav` | Native + C++ | Rejects mismatched sample rate |
| `test_stage3.py` | `test_audio_player_bypass_is_bit_exact` | `stemcore` C++ | `rate=1.0, st=0` exact (`atol=1e-6`), no tail |
| `test_stage3.py` | `test_audio_player_bypass_stream_has_zero_seam_pop` | `stemcore` C++ | Multi-chunk stream bit-exact |
| `test_stage3.py` | `test_audio_player_live_tempo_and_pitch_streaming` | `stemcore` C++ | `1.5x, +4 st` FFT peak within `±8 Hz` of `440 * 2^(4/12)`; seek to `2.0s` lands in `[1.9, 2.4]` |
| `test_stage3.py` | `test_audio_player_eof_drains_cleanly` | `stemcore` C++ | `is_playing == false`, `pos == duration` |
| `test_stage4.py` | `test_dark_palette_and_qss_defined` + `test_stem_colors_and_fallback` | Compose / SwiftUI | Exact hex tokens & unknown stem fallback `#6c8cff` |
| `test_stage5.py` | `test_export_wav16_wav24_and_flac`, `test_export_mixed_track`, `test_export_all_stems`, `test_export_invalid_format_raises` | Native Export | Format round-trip, muted stem excluded, invalid format rejected |
| `test_stage6.py` | `test_transpose_key_label`, `test_estimate_key_from_chroma_major_and_minor` | `stemcore` C++ | `C maj +2 -> D maj`, `A min -2 -> G min`, `Bb maj +2 -> C maj`, `B maj +1 -> C maj`, `A# minor` & `C major` KK profiles, flat fallback |
| `test_stage6.py` | `test_project_library_crud` | Android/iOS DB | Save, list desc, get, update JSON, delete |
| `test_stage7.py` | `test_triad_templates_shape_and_labels` | `stemcore` C++ | `24 × 12` templates containing `"C"` and `"Am"` |
| `test_stage7.py` | `test_segment_dataclasses` & `test_core_service_facade_initializes` | Native | Facade creates dirs + DB and starts empty |

*(Note: `LoopRegion`, `generate_metronome_click`, `LyricSegment`, and `build_demucs_command` tests are intentionally omitted from mobile scope per Section 2.2.)*

### 11.2 Mobile-Specific Scenarios (Not Present on Desktop)

1. **Model Download Resilience:** First-run missing model prompts download; airplane mode shows Retry; killing app mid-download resumes via HTTP `Range` or restarts cleanly; corrupted SHA-256 deletes `.part` and never loads corrupt model; insufficient storage blocks download gracefully; cellular warning appears when off Wi-Fi.
2. **Background Separation & Cancellation:** Screen lock / switch app mid-separation keeps Android Foreground Service running with live `%` notification; tapping Cancel in notification or UI aborts cleanly and cleans temp files.
3. **Audio Interruptions:** Incoming phone call pauses playback & resumes/stays paused properly on hangup; unplugging headphones/Bluetooth pauses immediately (no speaker blast).
4. **Memory Pressure (8-min 6-stem):** Run full 480s track separation on minimum-RAM target device (`TBD-06`) — must complete without OOM kill using disk-streamed chunks.
5. **Storage & Scoped Access:** Export to `MediaStore` / `Files` succeeds without legacy storage permissions; deleting a library item removes both DB row and `stem_dir` WAV files; app reinstall/container UUID change does not break relative `stem_dir` paths.
6. **Orientation & Accessibility:** Portrait phone layout scrolls practice bar cleanly without clipping; tablet landscape uses 2-column landing layout; TalkBack / VoiceOver announces Mute/Solo state, stem names, percentages, and key/tempo values.
7. **Golden Audio Parity:** Compare C++ `stemcore` output against Python `onnx_engine.py` golden WAV fixtures on `static/test-audio.mp3` (first 10s) — verify STFT/iSTFT roundtrip SNR `> 90 dB`, stem parity SNR threshold (`TBD-03`), BPM/Key/Chord match.

---

## 12. Automation Flows (Maestro E2E + CI)

### 12.1 Maestro E2E Flow Suite (`maestro/flows/`)

All flows below use the exact test IDs defined in Section 9.2. Replace `${APP_ID}` with `TBD-01`.

#### `01_landing_empty_and_credit.yaml`
```yaml
appId: ${APP_ID}
---
- launchApp:
    clearState: true
- assertVisible:
    id: landing_import_btn
- assertVisible:
    id: library_empty_label
- assertVisible: "No saved tracks yet."
- assertVisible: "Rajat Sharma"
```

#### `02_model_download_gate.yaml`
```yaml
appId: ${APP_ID}
---
- launchApp:
    clearState: true
    arguments:
      mockMissingModel: "true"
      mockFixtureAudio: "test-audio.mp3"
- tapOn:
    id: landing_import_btn
- tapOn:
    id: preset_picker
- tapOn:
    id: preset_option_6-stem
- tapOn:
    id: separate_btn
- assertVisible:
    id: model_dl_dialog
- tapOn:
    id: model_dl_cancel_btn
- assertVisible:
    id: ready_title
```

#### `03_preview_mixer_mute_solo_vol_pan.yaml` (Fast CI — no inference wait)
```yaml
appId: ${APP_ID}
---
- launchApp:
    arguments:
      preview: "true"
- assertVisible:
    id: mixer_title
- assertVisible: "Midnight Echoes"
- assertVisible:
    id: stem_strip_vocals
- assertVisible:
    id: stem_strip_drums
- assertVisible:
    id: stem_strip_bass
- assertVisible:
    id: stem_strip_guitar
- assertVisible:
    id: stem_strip_piano
- assertVisible:
    id: stem_strip_other
- tapOn:
    id: stem_mute_vocals
- tapOn:
    id: stem_mute_vocals
- tapOn:
    id: stem_solo_drums
- tapOn:
    id: stem_solo_drums
- tapOn:
    id: transport_play_btn
- tapOn:
    id: transport_stop_btn
```

#### `04_practice_key_tempo_chord_cloud.yaml`
```yaml
appId: ${APP_ID}
---
- launchApp:
    arguments:
      preview: "true"
- assertVisible: "Key: A minor"
- tapOn:
    id: practice_key_up_btn
- tapOn:
    id: practice_key_up_btn
- assertVisible: "Key: B minor"
- assertVisible: "+2 st"
- tapOn:
    id: practice_chords_btn
- assertVisible:
    id: chord_cloud_panel
- assertVisible:
    id: chord_chip_Bm
- tapOn:
    id: chord_cloud_panel
- tapOn:
    id: practice_key_reset_btn
- assertVisible: "Key: A minor"
- assertVisible: "0 st"
- tapOn:
    id: practice_tempo_reset_btn
- assertVisible: "1.00×"
```

#### `05_export_modes_and_conflict.yaml`
```yaml
appId: ${APP_ID}
---
- launchApp:
    arguments:
      preview: "true"
- tapOn:
    id: mixer_export_btn
- assertVisible:
    id: export_sheet
- tapOn:
    id: export_mode_single
- assertVisible:
    id: export_stem_picker
- tapOn:
    id: export_mode_mix
- tapOn:
    id: export_mode_all
- tapOn:
    id: export_cancel_btn
- assertVisible:
    id: mixer_title
```
*(Extend on real-separation CI lane with: export `wav24` mix → assert `toast_banner` `"Fresh off the studio desk!"` → export same file again → assert `conflict_dialog` → test `conflict_cancel_btn`, `conflict_rename_btn` with `"custom_mix_2"`, and `conflict_replace_btn`.)*

#### `06_real_separation_library_reopen_delete.yaml` (Nightly / Release Gate)
```yaml
appId: ${APP_ID}
---
- launchApp:
    clearState: true
    arguments:
      mockFixtureAudio: "test-audio.mp3"
- tapOn:
    id: landing_import_btn
- tapOn:
    id: preset_picker
- tapOn:
    id: preset_option_2-stem
- tapOn:
    id: separate_btn
- extendedWaitUntil:
    visible:
      id: stem_strip_vocals
    timeout: 300000
- assertVisible:
    id: stem_strip_no_vocals
- tapOn:
    id: mixer_new_track_btn
- assertVisible:
    id: library_item_0
- tapOn:
    id: library_item_0
- assertVisible:
    id: stem_strip_vocals
- tapOn:
    id: mixer_new_track_btn
- tapOn:
    id: library_delete_0
- assertVisible:
    id: library_empty_label
```

#### `07_cancel_separation.yaml`
```yaml
appId: ${APP_ID}
---
- launchApp:
    arguments:
      mockFixtureAudio: "test-audio.mp3"
- tapOn:
    id: landing_import_btn
- tapOn:
    id: separate_btn
- assertVisible:
    id: processing_cancel_btn
- tapOn:
    id: processing_cancel_btn
- assertVisible:
    id: ready_title
- assertVisible:
    id: separate_btn
```

### 12.2 Recommended CI Execution Matrix

| Pipeline Stage | Runner OS | Commands / Checks | Trigger |
| --- | --- | --- | --- |
| **Core C++ & Parity** | Linux | `cmake --build` + `ctest` (Catch2/GTest + golden STFT/mixer/KK/sanitize tests) | Every PR |
| **Android Unit + Build** | Linux | `./gradlew testDebugUnitTest assembleDebugAndroidTest` | Every PR |
| **Android Instrumented + Maestro (Fast)** | Linux (KVM Emulator) | `./gradlew connectedDebugAndroidTest` + `maestro test maestro/flows/01..05,07` | Every PR |
| **iOS Unit + Simulator Build** | macOS | `xcodebuild test` (unit + UI smoke) | Every PR |
| **iOS Maestro (Fast)** | macOS (Simulator) | `maestro test maestro/flows/01..05,07` | Every PR |
| **Full Real-Inference E2E** | Physical Android + iOS devices (or high-RAM runner) | `maestro test maestro/flows/06_real_separation_library_reopen_delete.yaml` + conflict export flow + 8-min RAM profiling | Nightly / Release |

---

## 13. Phased Migration Roadmap & Exit Criteria

1. **Phase 0 — Core & Quantization (`tools/` + `shared-core/`):** Export FP16 `.onnx` models, measure SNR vs. FP32 (`TBD-03`), generate golden fixtures from desktop Python (`test-audio.mp3` 10s), build `stemcore` with STFT/CaC/iSTFT, mixer, KK key, transpose, waveform peaks, and path sanitizer. **Exit:** 100% C++ unit & golden tests green.
2. **Phase 1 — Inference PoC & Model Downloader:** Build minimal Android & iOS shells integrating `onnxruntime-mobile`, disk-streamed overlap-add, cancellation, and resumable SHA-256 model downloader. **Exit:** Real 2/4/6-stem separation succeeds offline on physical Android + iOS devices without OOM.
3. **Phase 2 — Ingestion, Export & SQLite Library:** Add SAF/`MediaCodec` & `AVFoundation` ingestion, streaming export (resolve `TBD-05`), and relative-path `projects` SQLite store with disk cleanup on delete. **Exit:** All ingestion, export, security, and CRUD tests green.
4. **Phase 3 — Real-Time Mixer, DSP Playback & Analysis:** Hook Oboe & `AVAudioEngine` to `stemcore` producer-consumer DSP player (`TBD-04`), wire single-pass BPM/key/chord analyzer (`TBD-07`), handle audio focus & route changes. **Exit:** Zero seam pops, immediate bypass controls, smooth key/tempo shifts, chords track playhead.
5. **Phase 4 — Native UI & Accessibility:** Implement all 8 screens/modals in Compose & SwiftUI using exact Section 9.1 tokens, Section 9.3 messages, Section 9.2 test IDs, plain-text rendering, and foreground service notifications. **Exit:** Visual parity review + TalkBack/VoiceOver pass + `--preview` debug fixture working.
6. **Phase 5 — Automated QA, Profiling & Store Readiness:** Run full Maestro suite + nightly 8-min OOM/thermal soak + legal/license check (MIT + DSP + codecs) + finalize `TBD-01..07`. **Exit:** All PR & release gates green on both platforms.
