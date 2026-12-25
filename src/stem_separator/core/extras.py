"""Optional offline AI extras: lyric transcription and chord detection (SRS FR-4.3, FR-4.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stem_separator.audio.practice import NOTE_NAMES, estimate_key_from_chroma


@dataclass(frozen=True)
class LyricSegment:
    """Time-aligned lyric line transcribed offline via faster-whisper."""

    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class ChordSegment:
    """Time-aligned chord label detected offline."""

    start_seconds: float
    end_seconds: float
    chord: str


def transcribe_vocals(
    vocals_wav: str | Path,
    model_size: str = "base",
    device: str = "cpu",
) -> list[LyricSegment]:
    """Transcribe an isolated vocals stem locally using faster-whisper (SRS FR-4.4)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required for offline lyric transcription. "
            "Install with: pip install faster-whisper"
        ) from exc

    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(str(vocals_wav), vad_filter=True)
    return [
        LyricSegment(
            start_seconds=round(float(seg.start), 2),
            end_seconds=round(float(seg.end), 2),
            text=str(seg.text).strip(),
        )
        for seg in segments
        if str(seg.text).strip()
    ]


def _build_triad_templates() -> tuple[list[str], np.ndarray]:
    """Build normalized 12-bin chroma templates for major and minor triads."""
    labels: list[str] = []
    templates: list[np.ndarray] = []
    for root in range(12):
        maj = np.zeros(12, dtype=np.float32)
        maj[[root, (root + 4) % 12, (root + 7) % 12]] = 1.0
        labels.append(f"{NOTE_NAMES[root]}")
        templates.append(maj / np.linalg.norm(maj))

        min_t = np.zeros(12, dtype=np.float32)
        min_t[[root, (root + 3) % 12, (root + 7) % 12]] = 1.0
        labels.append(f"{NOTE_NAMES[root]}m")
        templates.append(min_t / np.linalg.norm(min_t))
    return labels, np.stack(templates, axis=0)


def _diatonic_chords_for_key(key_label: str) -> set[str]:
    """Return the 6 primary major/minor diatonic triad labels for a detected key."""
    parts = key_label.strip().split()
    if len(parts) < 2 or parts[0] not in NOTE_NAMES:
        return set()
    root = NOTE_NAMES.index(parts[0])
    mode = parts[1].lower()
    if mode == "minor":
        # i, III, iv, v, VI, VII
        offsets = [(0, "m"), (3, ""), (5, "m"), (7, "m"), (8, ""), (10, "")]
    else:
        # I, ii, iii, IV, V, vi
        offsets = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m")]
    return {f"{NOTE_NAMES[(root + off) % 12]}{suf}" for off, suf in offsets}


def detect_chords(wav_path: str | Path, hop_seconds: float = 1.0) -> list[ChordSegment]:
    """Detect time-aligned major/minor chords locally using harmonic beat-sync chroma (SRS FR-4.3)."""
    try:
        import librosa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "librosa is required for chord detection. Install with: pip install librosa"
        ) from exc

    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    y_harm = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)

    # Temporal median smoothing to suppress vibrato and transient noise
    try:
        from scipy.ndimage import median_filter  # type: ignore[import-untyped]

        chroma = median_filter(chroma, size=(1, 9))
    except Exception:
        pass

    # Detect key for a gentle diatonic prior (breaks ties in favor of in-key chords)
    key_label = estimate_key_from_chroma(chroma.mean(axis=1))
    diatonic = _diatonic_chords_for_key(key_label)

    # Beat-synchronous grouping (falls back to fixed hop_seconds if no beats found)
    _, beat_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
    beat_frames = np.asarray(beat_frames, dtype=np.int64)
    if beat_frames.size >= 2:
        boundaries = [0, *beat_frames.tolist(), chroma.shape[1]]
    else:
        frame_dur = float(librosa.frames_to_time(1, sr=sr))
        step = max(1, int(round(hop_seconds / max(frame_dur, 1e-6))))
        boundaries = list(range(0, chroma.shape[1], step)) + [chroma.shape[1]]

    labels, templates = _build_triad_templates()
    prior = np.array([1.08 if lbl in diatonic else 1.0 for lbl in labels], dtype=np.float32)

    results: list[ChordSegment] = []
    for start_f, end_f in zip(boundaries[:-1], boundaries[1:]):
        if end_f <= start_f:
            continue
        vec = chroma[:, start_f:end_f].mean(axis=1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            continue
        scores = (templates @ (vec / norm)) * prior
        chord_label = labels[int(np.argmax(scores))]
        start_s = round(float(librosa.frames_to_time(start_f, sr=sr)), 2)
        end_s = round(float(librosa.frames_to_time(end_f, sr=sr)), 2)
        if results and results[-1].chord == chord_label:
            prev = results[-1]
            results[-1] = ChordSegment(prev.start_seconds, end_s, chord_label)
        else:
            results.append(ChordSegment(start_s, end_s, chord_label))

    # Merge very short spurious blips (< 0.6s) into their predecessor
    smoothed: list[ChordSegment] = []
    for seg in results:
        if smoothed and (seg.end_seconds - seg.start_seconds) < 0.6:
            prev = smoothed[-1]
            smoothed[-1] = ChordSegment(prev.start_seconds, seg.end_seconds, prev.chord)
        elif smoothed and smoothed[-1].chord == seg.chord:
            prev = smoothed[-1]
            smoothed[-1] = ChordSegment(prev.start_seconds, seg.end_seconds, prev.chord)
        else:
            smoothed.append(seg)

    return smoothed
