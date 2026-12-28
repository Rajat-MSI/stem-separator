"""Practice toolkit: A/B looping, key transposition, metronome, DSP, and BPM/key analysis (SRS FR-3.2-3.4, FR-4.1-4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_ENHARMONIC_TO_SHARP = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}


@dataclass(frozen=True)
class LoopRegion:
    """Gapless A/B loop region in seconds (SRS FR-3.4)."""

    start_seconds: float
    end_seconds: float
    enabled: bool = True

    def is_valid(self) -> bool:
        return self.enabled and self.end_seconds > self.start_seconds and self.start_seconds >= 0.0

    def to_frames(self, sample_rate: int) -> tuple[int, int]:
        return (
            int(round(max(0.0, self.start_seconds) * sample_rate)),
            int(round(max(0.0, self.end_seconds) * sample_rate)),
        )


def transpose_key_label(key_label: str, semitones: int) -> str:
    """Transpose a musical key string (e.g. 'C major', 'F# minor') by semitones (-12..+12)."""
    parts = key_label.strip().split(maxsplit=1)
    if not parts:
        return key_label
    root = _ENHARMONIC_TO_SHARP.get(parts[0], parts[0])
    if root not in NOTE_NAMES:
        return key_label
    suffix = f" {parts[1]}" if len(parts) > 1 else ""
    new_idx = (NOTE_NAMES.index(root) + int(semitones)) % 12
    return f"{NOTE_NAMES[new_idx]}{suffix}"


def transpose_chord_label(chord: str, semitones: int) -> str:
    """Transpose a bare chord symbol (e.g. 'Am', 'F#m', 'Bb', 'C') by semitones."""
    text = chord.strip()
    if not text or int(semitones) == 0:
        return text
    if len(text) >= 2 and text[1] in ("#", "b"):
        raw_root, suffix = text[:2], text[2:]
    else:
        raw_root, suffix = text[:1], text[1:]
    root = _ENHARMONIC_TO_SHARP.get(raw_root, raw_root)
    if root not in NOTE_NAMES:
        return text
    new_idx = (NOTE_NAMES.index(root) + int(semitones)) % 12
    return f"{NOTE_NAMES[new_idx]}{suffix}"


def generate_metronome_click(
    bpm: float,
    duration_seconds: float,
    sample_rate: int = 44100,
    subdivision: float = 1.0,
    count_in_bars: int = 0,
    beats_per_bar: int = 4,
) -> np.ndarray:
    """Generate a stereo float32 click track stem aligned to the given BPM (SRS FR-4.2)."""
    if bpm <= 0:
        raise ValueError("BPM must be positive.")
    if subdivision not in (0.5, 1.0, 2.0):
        raise ValueError("Subdivision must be 0.5, 1.0, or 2.0.")

    beat_interval = 60.0 / bpm
    click_interval = beat_interval / subdivision
    count_in_seconds = max(0, count_in_bars) * beats_per_bar * beat_interval
    total_seconds = max(0.0, duration_seconds) + count_in_seconds
    total_frames = int(round(total_seconds * sample_rate))

    track = np.zeros((total_frames, 2), dtype=np.float32)
    if total_frames == 0:
        return track

    click_len = min(int(0.025 * sample_rate), total_frames)
    t = np.arange(click_len, dtype=np.float32) / sample_rate
    env = np.exp(-t * 140.0)
    accent_wave = (np.sin(2.0 * np.pi * 1200.0 * t) * env * 0.65).astype(np.float32)
    normal_wave = (np.sin(2.0 * np.pi * 800.0 * t) * env * 0.45).astype(np.float32)

    ticks_per_bar = max(1, int(round(beats_per_bar * subdivision)))
    step_idx = 0
    while True:
        pos_frames = int(round(step_idx * click_interval * sample_rate))
        if pos_frames >= total_frames:
            break
        end_frames = min(total_frames, pos_frames + click_len)
        seg_len = end_frames - pos_frames
        wave = accent_wave if (step_idx % ticks_per_bar == 0) else normal_wave
        track[pos_frames:end_frames, 0] += wave[:seg_len]
        track[pos_frames:end_frames, 1] += wave[:seg_len]
        step_idx += 1

    return np.clip(track, -1.0, 1.0)


def time_stretch_and_pitch_shift(
    audio: np.ndarray,
    sample_rate: int = 44100,
    rate: float = 1.0,
    semitones: int = 0,
) -> np.ndarray:
    """Apply time-stretching (0.5x-2.0x) and pitch shifting (-12..+12) via Rubber Band."""
    clamped_rate = max(0.5, min(2.0, float(rate)))
    clamped_semi = max(-12, min(12, int(semitones)))
    if clamped_rate == 1.0 and clamped_semi == 0:
        return np.asarray(audio, dtype=np.float32)

    try:
        import pyrubberband as pyrb  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "pyrubberband is required for time-stretch/pitch-shift. Install with: pip install pyrubberband"
        ) from exc

    out = np.asarray(audio, dtype=np.float32)
    if clamped_rate != 1.0:
        out = pyrb.time_stretch(out, sample_rate, clamped_rate)
    if clamped_semi != 0:
        out = pyrb.pitch_shift(out, sample_rate, clamped_semi)
    return np.asarray(out, dtype=np.float32)


def _build_atempo_chain(factor: float) -> str:
    """Build FFmpeg atempo filter chain (each stage must be in [0.5, 2.0])."""
    stages: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.6f}")
    return ",".join(stages)


def transform_audio_ffmpeg(
    audio: np.ndarray,
    sample_rate: int = 44100,
    rate: float = 1.0,
    semitones: int = 0,
) -> np.ndarray:
    """High-quality pitch-shift and tempo-change via bundled FFmpeg (no rubberband binary needed)."""
    import subprocess
    import tempfile

    import soundfile as sf  # type: ignore[import-untyped]

    from stem_separator.audio.ingestion import (
        FFMPEG_TIMEOUT_SECONDS,
        find_ffmpeg,
        subprocess_no_window_kwargs,
        validate_safe_media_path,
    )

    clamped_rate = max(0.5, min(2.0, float(rate)))
    clamped_semi = max(-12, min(12, int(semitones)))
    if clamped_rate == 1.0 and clamped_semi == 0:
        return np.asarray(audio, dtype=np.float32)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return time_stretch_and_pitch_shift(audio, sample_rate, clamped_rate, clamped_semi)

    pitch_factor = 2.0 ** (clamped_semi / 12.0)
    tempo_compensation = clamped_rate / pitch_factor
    new_sr = int(round(sample_rate * pitch_factor))
    filters = f"asetrate={new_sr},aresample={sample_rate},{_build_atempo_chain(tempo_compensation)}"

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as in_tmp:
        in_path = Path(in_tmp.name)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_tmp:
        out_path = Path(out_tmp.name)

    try:
        sf.write(str(in_path), np.asarray(audio, dtype=np.float32), sample_rate, subtype="FLOAT")
        safe_in = validate_safe_media_path(in_path)
        safe_out = validate_safe_media_path(out_path)
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                safe_in,
                "-af",
                filters,
                "-c:a",
                "pcm_f32le",
                safe_out,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg DSP transform failed: {(proc.stderr or '').strip()}")
        out_data, _ = sf.read(str(out_path), dtype="float32", always_2d=True)
        return out_data
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"FFmpeg DSP transform timed out after {FFMPEG_TIMEOUT_SECONDS}s."
        ) from exc
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


# Krumhansl-Kessler tonal hierarchy profiles for major and minor keys
_KK_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KK_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def estimate_key_from_chroma(chroma_mean: np.ndarray) -> str:
    """Estimate musical key (major or minor) via Krumhansl-Kessler profile correlation."""
    vec = np.asarray(chroma_mean, dtype=np.float64)
    if vec.shape != (12,) or float(np.std(vec)) <= 1e-8:
        return "C major"

    best_score = -2.0
    best_key = "C major"
    for root in range(12):
        maj_score = float(np.corrcoef(vec, np.roll(_KK_MAJOR_PROFILE, root))[0, 1])
        if maj_score > best_score:
            best_score = maj_score
            best_key = f"{NOTE_NAMES[root]} major"

        min_score = float(np.corrcoef(vec, np.roll(_KK_MINOR_PROFILE, root))[0, 1])
        if min_score > best_score:
            best_score = min_score
            best_key = f"{NOTE_NAMES[root]} minor"

    return best_key


def analyze_bpm_and_key(wav_path: str | Path) -> tuple[float, Optional[str]]:
    """Detect average BPM and estimated musical key (major/minor) using librosa (SRS FR-4.1)."""
    try:
        import librosa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "librosa is required for BPM/key detection. Install with: pip install librosa"
        ) from exc

    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])

    # Isolate harmonic content so drums/percussion do not skew key detection
    y_harm = librosa.effects.harmonic(y)
    chroma_mean = librosa.feature.chroma_cqt(y=y_harm, sr=sr).mean(axis=1)
    return round(bpm, 1), estimate_key_from_chroma(chroma_mean)
