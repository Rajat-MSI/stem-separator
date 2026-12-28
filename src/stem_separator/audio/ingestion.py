"""Local audio ingestion, validation, and normalization (SRS FR-1.1 to FR-1.4)."""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from stem_separator.config import (
    AppConfig,
    MAX_DURATION_SECONDS,
    MAX_INPUT_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)

FFMPEG_TIMEOUT_SECONDS = 120
FFPROBE_TIMEOUT_SECONDS = 30
# Guard against crafted headers requesting multi-GB buffers in soundfile fallback
MAX_DECODE_FRAMES = int(MAX_DURATION_SECONDS * 96000) + 96000


class AudioIngestionError(Exception):
    """Base error for audio import failures."""


class UnsupportedFormatError(AudioIngestionError):
    """Raised when the imported file extension is not supported."""


class DurationLimitExceededError(AudioIngestionError):
    """Raised when a track exceeds the configured maximum duration (8 minutes)."""

    def __init__(self, duration_seconds: float, max_seconds: float) -> None:
        self.duration_seconds = duration_seconds
        self.max_seconds = max_seconds
        mins = int(duration_seconds // 60)
        secs = int(duration_seconds % 60)
        max_mins = int(max_seconds // 60)
        max_secs = int(max_seconds % 60)
        super().__init__(
            f"Track duration ({mins}:{secs:02d}) exceeds the {max_mins}:{max_secs:02d} limit."
        )


class FFmpegNotFoundError(AudioIngestionError):
    """Raised when FFmpeg is required to decode a file but is not available."""


class AudioDecodeError(AudioIngestionError):
    """Raised when decoding or normalizing an audio/video file fails."""


@dataclass(frozen=True)
class IngestedTrack:
    """Metadata for a validated and normalized local track."""

    source_path: Path
    cached_wav_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    file_hash: str
    was_video: bool


class FileSizeLimitExceededError(AudioIngestionError):
    """Raised when an input file exceeds the configured maximum byte size."""

    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"File size ({size_bytes / (1024 * 1024):.1f} MiB) exceeds the "
            f"{max_bytes / (1024 * 1024):.1f} MiB limit."
        )


def subprocess_no_window_kwargs() -> dict[str, int]:
    """Return subprocess kwargs that suppress console windows on Windows."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def validate_safe_media_path(path: Path) -> str:
    """Return a resolved absolute media path safe from FFmpeg flag/protocol injection."""
    resolved = Path(path).expanduser().resolve()
    text = str(resolved)
    if not text or text.startswith("-") or "\x00" in text:
        raise AudioIngestionError(f"Invalid media path: {path}")
    return text


def find_ffmpeg() -> Optional[str]:
    """Return path to an FFmpeg executable (system PATH or imageio-ffmpeg)."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe() -> Optional[str]:
    """Return path to ffprobe on PATH if available."""
    return shutil.which("ffprobe")


def validate_source_file(path: Path, max_file_bytes: int = MAX_INPUT_FILE_BYTES) -> Path:
    """Validate that the source file exists, has a supported extension, and is within size limits."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise AudioIngestionError(f"File not found: {resolved}")
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported file format '{ext or '<none>'}'. Supported formats: {supported}"
        )
    size_bytes = resolved.stat().st_size
    if size_bytes > max_file_bytes:
        raise FileSizeLimitExceededError(size_bytes, max_file_bytes)
    return resolved


def compute_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a short SHA-256 hash of a file for deterministic cache keys."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def probe_duration(path: Path) -> Optional[float]:
    """Return finite duration in seconds using soundfile or ffprobe, or None if unavailable."""
    # Fast path via soundfile (WAV, FLAC, OGG, AIFF, etc.)
    try:
        import soundfile as sf  # type: ignore[import-untyped]

        info = sf.info(str(path))
        if math.isfinite(info.duration) and info.duration > 0:
            return float(info.duration)
    except Exception:
        pass

    # Fallback to ffprobe
    ffprobe = find_ffprobe()
    if ffprobe:
        try:
            safe_path = validate_safe_media_path(path)
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    safe_path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=FFPROBE_TIMEOUT_SECONDS,
                check=False,
                **subprocess_no_window_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                if math.isfinite(val) and val > 0:
                    return val
        except Exception:
            pass

    return None


def _ensure_stereo_and_resample(
    data: np.ndarray,
    orig_sr: int,
    target_sr: int,
    target_channels: int = 2,
) -> np.ndarray:
    """Convert audio array (frames, channels) to target channels and sample rate."""
    if data.ndim == 1:
        data = data[:, np.newaxis]

    # Channel normalization
    if data.shape[1] == 1 and target_channels == 2:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > target_channels:
        data = data[:, :target_channels]

    # Sample-rate conversion (prefer soxr for speed & audio quality, fallback to np.interp)
    if orig_sr != target_sr and len(data) > 1:
        new_length = int(round(len(data) * (target_sr / orig_sr)))
        resampled: Optional[np.ndarray] = None
        try:
            import soxr  # type: ignore[import-untyped]

            src_f32 = np.asarray(data, dtype=np.float32)
            conv = np.asarray(soxr.resample(src_f32, orig_sr, target_sr, quality="HQ"), dtype=np.float32)
            if conv.ndim == 1:
                conv = conv[:, np.newaxis]
            if conv.shape[0] > new_length:
                conv = conv[:new_length]
            elif conv.shape[0] < new_length:
                pad = np.repeat(conv[-1:], new_length - conv.shape[0], axis=0)
                conv = np.concatenate([conv, pad], axis=0)
            resampled = conv
        except Exception:
            resampled = None

        if resampled is None:
            orig_x = np.linspace(0.0, 1.0, len(data), endpoint=False)
            target_x = np.linspace(0.0, 1.0, new_length, endpoint=False)
            resampled = np.empty((new_length, data.shape[1]), dtype=np.float32)
            for ch in range(data.shape[1]):
                resampled[:, ch] = np.interp(target_x, orig_x, data[:, ch])
        data = resampled

    return data.astype(np.float32, copy=False)


def _decode_with_ffmpeg(
    source_path: Path,
    output_wav: Path,
    sample_rate: int,
    channels: int,
    max_duration_seconds: float = MAX_DURATION_SECONDS,
) -> None:
    """Decode and normalize audio/video to stereo PCM WAV using FFmpeg safely."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise FFmpegNotFoundError(
            "FFmpeg is required to decode this format. Install FFmpeg or `pip install imageio-ffmpeg`."
        )

    safe_in = validate_safe_media_path(source_path)
    safe_out = validate_safe_media_path(output_wav)
    # Stop decoding just past the duration ceiling to prevent disk/CPU decode bombs
    decode_cap = f"{max_duration_seconds + 1.0:.3f}"

    cmd = [
        ffmpeg,
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        safe_in,
        "-t",
        decode_cap,
        "-vn",
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s24le",
        safe_out,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
            **subprocess_no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError(
            f"Decoding '{source_path.name}' timed out after {FFMPEG_TIMEOUT_SECONDS}s."
        ) from exc

    if proc.returncode != 0 or not output_wav.exists():
        stderr = (proc.stderr or "").strip()
        raise AudioDecodeError(f"FFmpeg failed to decode '{source_path.name}': {stderr}")


def _decode_with_soundfile(
    source_path: Path,
    output_wav: Path,
    sample_rate: int,
    channels: int,
    subtype: str,
    max_duration_seconds: float = MAX_DURATION_SECONDS,
) -> float:
    """Decode audio via soundfile and normalize to target WAV format."""
    import soundfile as sf  # type: ignore[import-untyped]

    info = sf.info(str(source_path))
    if not math.isfinite(info.duration) or info.duration <= 0:
        raise AudioDecodeError(f"Invalid audio duration in '{source_path.name}'.")
    if info.duration > max_duration_seconds:
        raise DurationLimitExceededError(float(info.duration), max_duration_seconds)
    if info.frames > MAX_DECODE_FRAMES or info.samplerate <= 0:
        raise AudioDecodeError(f"Unsupported or excessive audio frame count in '{source_path.name}'.")

    data, orig_sr = sf.read(str(source_path), dtype="float32", always_2d=True)
    normalized = _ensure_stereo_and_resample(data, orig_sr, sample_rate, channels)
    sf.write(str(output_wav), normalized, sample_rate, subtype=subtype)
    return float(len(normalized) / sample_rate)


def ingest_audio(source_path: str | Path, config: Optional[AppConfig] = None) -> IngestedTrack:
    """Validate, enforce the 8-minute limit, and normalize a track into the local cache.

    Args:
        source_path: Path to an audio or supported video file.
        config: Optional AppConfig overriding defaults (cache dir, limits, sample rate).

    Returns:
        IngestedTrack pointing to the cached normalized stereo WAV file.
    """
    cfg = config or AppConfig()
    cfg.ensure_directories()

    resolved = validate_source_file(Path(source_path), max_file_bytes=cfg.max_file_bytes)
    was_video = resolved.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS

    # Check duration before expensive decoding when possible
    probed = probe_duration(resolved)
    if probed is not None and probed > cfg.max_duration_seconds:
        raise DurationLimitExceededError(probed, cfg.max_duration_seconds)

    file_hash = compute_file_hash(resolved)
    cached_wav = cfg.cache_dir / f"{file_hash}_{cfg.sample_rate}_{cfg.channels}ch.wav"

    if cached_wav.exists():
        duration = probe_duration(cached_wav)
        if duration is not None:
            if not math.isfinite(duration) or duration > cfg.max_duration_seconds:
                cached_wav.unlink(missing_ok=True)
                raise DurationLimitExceededError(duration, cfg.max_duration_seconds)
            return IngestedTrack(
                source_path=resolved,
                cached_wav_path=cached_wav,
                duration_seconds=duration,
                sample_rate=cfg.sample_rate,
                channels=cfg.channels,
                file_hash=file_hash,
                was_video=was_video,
            )

    # Decode into a temporary file then move atomically
    temp_wav = cached_wav.with_suffix(".tmp.wav")
    try:
        if was_video or resolved.suffix.lower() not in {".wav", ".flac", ".ogg", ".aiff", ".aif"}:
            _decode_with_ffmpeg(
                resolved, temp_wav, cfg.sample_rate, cfg.channels, cfg.max_duration_seconds
            )
        else:
            try:
                _decode_with_soundfile(
                    resolved,
                    temp_wav,
                    cfg.sample_rate,
                    cfg.channels,
                    cfg.subtype,
                    cfg.max_duration_seconds,
                )
            except DurationLimitExceededError:
                raise
            except Exception:
                _decode_with_ffmpeg(
                    resolved, temp_wav, cfg.sample_rate, cfg.channels, cfg.max_duration_seconds
                )

        duration = probe_duration(temp_wav)
        if duration is None or not math.isfinite(duration):
            raise AudioDecodeError(f"Could not determine duration of decoded file: {temp_wav}")

        if duration > cfg.max_duration_seconds:
            raise DurationLimitExceededError(duration, cfg.max_duration_seconds)

        temp_wav.replace(cached_wav)
    except Exception:
        temp_wav.unlink(missing_ok=True)
        raise

    return IngestedTrack(
        source_path=resolved,
        cached_wav_path=cached_wav,
        duration_seconds=duration,
        sample_rate=cfg.sample_rate,
        channels=cfg.channels,
        file_hash=file_hash,
        was_video=was_video,
    )
