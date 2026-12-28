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
    subprocess_no_window_kwargs,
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


_EXPORT_BLOCK_FRAMES = 65536
_EXPORT_DSP_CHUNK_SECONDS = 4.0
_EXPORT_DSP_PAD_SECONDS = 0.08


def _encode_wav_to_mp3(source_wav: Path, target_mp3: Path) -> None:
    """Encode an existing WAV file to 320 kbps MP3 via FFmpeg with safety flags."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ExportError(
            "FFmpeg is required for MP3 export. Install FFmpeg or `pip install imageio-ffmpeg`."
        )
    safe_in = validate_safe_media_path(source_wav)
    safe_out = validate_safe_media_path(target_mp3)
    try:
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
            **subprocess_no_window_kwargs(),
        )
        if proc.returncode != 0 or not target_mp3.exists():
            raise ExportError(f"FFmpeg MP3 export failed: {(proc.stderr or '').strip()}")
    except subprocess.TimeoutExpired as exc:
        raise ExportError(
            f"FFmpeg MP3 export timed out after {FFMPEG_TIMEOUT_SECONDS}s."
        ) from exc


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
        if not find_ffmpeg():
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
            _encode_wav_to_mp3(temp_wav_path, target)
        finally:
            if temp_wav_path is not None:
                temp_wav_path.unlink(missing_ok=True)
        return target

    sf.write(str(target), data, sample_rate, subtype=spec["subtype"])
    return target


def export_mixer_streaming(
    mixer: MultiTrackMixer,
    output_path: str | Path,
    fmt: str = "wav24",
    rate: float = 1.0,
    semitones: int = 0,
) -> Path:
    """Stream-render the mixer (with optional tempo/pitch shift) in bounded-RAM chunks."""
    import soundfile as sf  # type: ignore[import-untyped]

    total_frames = mixer.num_frames
    if total_frames == 0:
        raise ExportError("Cannot export: no stems are loaded in the mixer.")

    spec = _validate_format(fmt)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() != spec["ext"]:
        target = target.with_suffix(spec["ext"])

    is_mp3 = fmt.lower() == "mp3"
    if is_mp3 and not find_ffmpeg():
        raise ExportError(
            "FFmpeg is required for MP3 export. Install FFmpeg or `pip install imageio-ffmpeg`."
        )

    sr = mixer.sample_rate
    use_dsp = abs(float(rate) - 1.0) > 1e-4 or int(semitones) != 0
    time_stretch_fn = None
    if use_dsp:
        from pedalboard import time_stretch  # type: ignore[import-untyped]

        time_stretch_fn = time_stretch

    temp_wav_path: Path | None = None
    if is_mp3:
        with tempfile.NamedTemporaryFile(
            suffix=".wav", dir=str(target.parent), delete=False
        ) as tmp:
            temp_wav_path = Path(tmp.name)
        write_path = temp_wav_path
        subtype = "PCM_24"
    else:
        write_path = target
        subtype = spec["subtype"]

    try:
        chunk_frames = (
            max(_EXPORT_BLOCK_FRAMES, int(round(_EXPORT_DSP_CHUNK_SECONDS * sr)))
            if use_dsp
            else _EXPORT_BLOCK_FRAMES
        )
        pad_frames = int(round(_EXPORT_DSP_PAD_SECONDS * sr)) if use_dsp else 0
        mix_buf = np.empty((chunk_frames, 2), dtype=np.float32)

        with sf.SoundFile(
            str(write_path),
            mode="w",
            samplerate=sr,
            channels=2,
            subtype=subtype,
        ) as out_file:
            pos = 0
            while pos < total_frames:
                cur_len = min(chunk_frames, total_frames - pos)
                if not use_dsp:
                    block = mixer.mix_block_into(pos, cur_len, mix_buf)
                    np.clip(block, -1.0, 1.0, out=block)
                    out_file.write(block)
                else:
                    padded_start = max(0, pos - pad_frames)
                    left_pad = pos - padded_start
                    padded_end = min(total_frames, pos + cur_len + pad_frames)
                    right_pad = padded_end - (pos + cur_len)
                    mixed = mixer.mix_block(padded_start, padded_end - padded_start)
                    if mixed.shape[0] < 2048:
                        block = mixer.mix_block(pos, cur_len)
                    else:
                        stretched = time_stretch_fn(  # type: ignore[misc]
                            np.ascontiguousarray(mixed.T, dtype=np.float32),
                            sr,
                            stretch_factor=float(rate),
                            pitch_shift_in_semitones=float(semitones),
                            high_quality=True,
                            preserve_formants=True,
                        )
                        out = np.ascontiguousarray(stretched.T, dtype=np.float32)
                        trim_left = int(round(left_pad / float(rate)))
                        trim_right = int(round(right_pad / float(rate)))
                        if trim_left >= out.shape[0]:
                            trim_left = 0
                        end_idx = out.shape[0] - trim_right if trim_right > 0 else out.shape[0]
                        if end_idx <= trim_left:
                            end_idx = out.shape[0]
                        block = out[trim_left:end_idx]
                    np.clip(block, -1.0, 1.0, out=block)
                    out_file.write(block)
                pos += cur_len

        if is_mp3 and temp_wav_path is not None:
            _encode_wav_to_mp3(temp_wav_path, target)
    except Exception:
        if not is_mp3 and target.exists():
            target.unlink(missing_ok=True)
        raise
    finally:
        if temp_wav_path is not None:
            temp_wav_path.unlink(missing_ok=True)

    return target


def export_mixed_track(
    mixer: MultiTrackMixer,
    output_path: str | Path,
    fmt: str = "wav24",
) -> Path:
    """Render the current mixer state (volume/mute/solo/pan) and export it."""
    return export_mixer_streaming(mixer, output_path, fmt=fmt)


def export_all_stems(
    stem_paths: Mapping[str, str | Path],
    output_dir: str | Path,
    fmt: str = "wav24",
) -> dict[str, Path]:
    """Export every stem file in `stem_paths` into `output_dir` using bounded-RAM streaming."""
    import soundfile as sf  # type: ignore[import-untyped]

    spec = _validate_format(fmt)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_mp3 = fmt.lower() == "mp3"
    if is_mp3 and not find_ffmpeg():
        raise ExportError(
            "FFmpeg is required for MP3 export. Install FFmpeg or `pip install imageio-ffmpeg`."
        )

    exported: dict[str, Path] = {}
    for name, src in stem_paths.items():
        dest = resolve_safe_child_path(out_dir, name, fallback="stem")
        if dest.suffix.lower() != spec["ext"]:
            dest = dest.with_suffix(spec["ext"])

        if is_mp3:
            temp_wav_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".wav", dir=str(out_dir), delete=False
                ) as tmp:
                    temp_wav_path = Path(tmp.name)
                with sf.SoundFile(str(src), mode="r") as in_f:
                    with sf.SoundFile(
                        str(temp_wav_path),
                        mode="w",
                        samplerate=in_f.samplerate,
                        channels=2,
                        subtype="PCM_24",
                    ) as out_f:
                        for block in in_f.blocks(
                            blocksize=_EXPORT_BLOCK_FRAMES, dtype="float32", always_2d=True
                        ):
                            if block.shape[1] == 1:
                                block = np.repeat(block, 2, axis=1)
                            elif block.shape[1] > 2:
                                block = block[:, :2]
                            np.clip(block, -1.0, 1.0, out=block)
                            out_f.write(block)
                _encode_wav_to_mp3(temp_wav_path, dest)
            finally:
                if temp_wav_path is not None:
                    temp_wav_path.unlink(missing_ok=True)
        else:
            try:
                with sf.SoundFile(str(src), mode="r") as in_f:
                    with sf.SoundFile(
                        str(dest),
                        mode="w",
                        samplerate=in_f.samplerate,
                        channels=2,
                        subtype=spec["subtype"],
                    ) as out_f:
                        for block in in_f.blocks(
                            blocksize=_EXPORT_BLOCK_FRAMES, dtype="float32", always_2d=True
                        ):
                            if block.shape[1] == 1:
                                block = np.repeat(block, 2, axis=1)
                            elif block.shape[1] > 2:
                                block = block[:, :2]
                            np.clip(block, -1.0, 1.0, out=block)
                            out_f.write(block)
            except Exception:
                dest.unlink(missing_ok=True)
                raise
        exported[name] = dest
    return exported
