"""Optional offline AI extras: lyric transcription and chord detection (SRS FR-4.3, FR-4.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stem_separator.audio.practice import NOTE_NAMES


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


def detect_chords(wav_path: str | Path, hop_seconds: float = 1.0) -> list[ChordSegment]:
    """Detect simple time-aligned major/minor chords locally using librosa (SRS FR-4.3)."""
    try:
        import librosa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "librosa is required for chord detection. Install with: pip install librosa"
        ) from exc

    y, sr = librosa.load(str(wav_path), mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    frame_duration = librosa.frames_to_time(1, sr=sr)
    group_size = max(1, int(round(hop_seconds / max(frame_duration, 1e-6))))

    labels, templates = _build_triad_templates()
    results: list[ChordSegment] = []

    for start_f in range(0, chroma.shape[1], group_size):
        end_f = min(chroma.shape[1], start_f + group_size)
        vec = chroma[:, start_f:end_f].mean(axis=1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            continue
        scores = templates @ (vec / norm)
        chord_label = labels[int(np.argmax(scores))]
        start_s = round(start_f * frame_duration, 2)
        end_s = round(end_f * frame_duration, 2)
        if results and results[-1].chord == chord_label:
            prev = results[-1]
            results[-1] = ChordSegment(prev.start_seconds, end_s, chord_label)
        else:
            results.append(ChordSegment(start_s, end_s, chord_label))

    return results
