"""Audio export for individual stems, all stems, or mixed tracks (SRS FR-5.3)."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np

from stem_separator.audio.ingestion import (
    FFMPEG_TIMEOUT_SECONDS,
    find_ffmpeg,
    validate_safe_media_path,
)
from stem_separator.audio.mixer import MultiTrackMixer

EXPORT_FORMATS: dict[str, dict[str, str]] = {
    "wav16": {"ext": ".wav", "label": "WAV (16-bit)", "subtype": "PCM_16"},
    "wav24": {"ext": ".wav", "label": "WAV (24-bit)", "subtype": "PCM_24"},
    "flac": {"ext": ".flac", "label": "FLAC", "subtype": "PCM_24"},
    "mp3": {"ext": ".mp3", "label": "MP3 (320 kbps)", "subtype": ""},
    "ogg": {"ext": ".ogg", "label": "OGG Vorbis", "subtype": "VORBIS"},
}

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_UNSAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class ExportError(Exception):
    """Raised when exporting audio fails."""


def sanitize_filename_component(name: str, fallback: str = "track") -> str:
    """Sanitize a single folder or filename segment against traversal and reserved OS names."""
    cleaned = _UNSAFE_NAME_RE.sub("", name).replace("..", "")
    cleaned = cleaned.strip(" .").lstrip("-")
    if not cleaned:
        return fallback
    stem_upper = cleaned.split(".", 1)[0].upper()
    if stem_upper in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:120]


def resolve_safe_child_path(base_dir: str | Path, child_name: str, fallback: str = "track") -> Path:
    """Resolve `child_name` under `base_dir` and enforce containment against path traversal."""
    root = Path(base_dir).expanduser().resolve()
    safe_name = sanitize_filename_component(child_name, fallback=fallback)
    candidate = (root / safe_name).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ExportError(f"Unsafe export path rejected: {child_name!r}")
    return candidate


def _validate_format(fmt: str) -> dict[str, str]:
    key = fmt.lower()
    if key not in EXPORT_FORMATS:
        supported = ", ".join(EXPORT_FORMATS.keys())
        raise ExportError(f"Unsupported export format '{fmt}'. Supported: {supported}")
    return EXPORT_FORMATS[key]


def export_audio_array(
    audio: np.ndarray,
    output_path: str | Path,
    sample_rate: int = 44100,
    fmt: str = "wav24",
) -> Path:
    """Export a float32 stereo numpy array to WAV (16/24-bit), FLAC, OGG, or MP3 (320 kbps)."""
    import soundfile as sf  # type: ignore[import-untyped]

    spec = _validate_format(fmt)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() != spec["ext"]:
        target = target.with_suffix(spec["ext"])

    data = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if data.ndim == 1:
        data = np.repeat(data[:, np.newaxis], 2, axis=1)

    if fmt.lower() == "mp3":
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise ExportError(
                "FFmpeg is required for MP3 export. Install FFmpeg or `pip install imageio-ffmpeg`."
            )
        temp_wav_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav", dir=str(target.parent), delete=False
            ) as tmp:
                temp_wav_path = Path(tmp.name)
            sf.write(str(temp_wav_path), data, sample_rate, subtype="PCM_24")
            safe_in = validate_safe_media_path(temp_wav_path)
            safe_out = validate_safe_media_path(target)
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    safe_in,
                    "-b:a",
                    "320k",
                    safe_out,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=FFMPEG_TIMEOUT_SECONDS,
                check=False,
            )
            if proc.returncode != 0 or not target.exists():
                raise ExportError(f"FFmpeg MP3 export failed: {(proc.stderr or '').strip()}")
        except subprocess.TimeoutExpired as exc:
            raise ExportError(
                f"FFmpeg MP3 export timed out after {FFMPEG_TIMEOUT_SECONDS}s."
            ) from exc
        finally:
            if temp_wav_path is not None:
                temp_wav_path.unlink(missing_ok=True)
        return target

    sf.write(str(target), data, sample_rate, subtype=spec["subtype"])
    return target


def export_mixed_track(
    mixer: MultiTrackMixer,
    output_path: str | Path,
    fmt: str = "wav24",
) -> Path:
    """Render the current mixer state (volume/mute/solo/pan) and export it."""
    if mixer.num_frames == 0:
        raise ExportError("Cannot export: no stems are loaded in the mixer.")
    mixed = mixer.mix_full(clip=True)
    return export_audio_array(mixed, output_path, sample_rate=mixer.sample_rate, fmt=fmt)


def export_all_stems(
    stem_paths: Mapping[str, str | Path],
    output_dir: str | Path,
    fmt: str = "wav24",
) -> dict[str, Path]:
    """Export every stem file in `stem_paths` into `output_dir` using the chosen format."""
    import soundfile as sf  # type: ignore[import-untyped]

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    for name, src in stem_paths.items():
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        dest = resolve_safe_child_path(out_dir, name, fallback="stem")
        exported[name] = export_audio_array(data, dest, sample_rate=sr, fmt=fmt)
    return exported
