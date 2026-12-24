"""Unit tests for Stage 1 audio ingestion and validation."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from stem_separator.audio.ingestion import (
    AudioIngestionError,
    DurationLimitExceededError,
    UnsupportedFormatError,
    _ensure_stereo_and_resample,
    validate_source_file,
)
from stem_separator.config import AppConfig


def _write_test_wav(path: Path, sample_rate: int = 44100, seconds: float = 0.5, channels: int = 1) -> None:
    frames = int(sample_rate * seconds)
    samples = np.zeros((frames, channels), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def test_validate_source_file_missing(tmp_path: Path) -> None:
    with pytest.raises(AudioIngestionError, match="File not found"):
        validate_source_file(tmp_path / "does_not_exist.wav")


def test_validate_source_file_unsupported_extension(tmp_path: Path) -> None:
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match="Unsupported file format"):
        validate_source_file(bad)


def test_validate_source_file_accepts_supported_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_test_wav(wav_path)
    assert validate_source_file(wav_path) == wav_path.resolve()


def test_duration_limit_exceeded_message() -> None:
    err = DurationLimitExceededError(500.0, 480.0)
    assert "8:20" in str(err)
    assert "8:00" in str(err)


def test_ensure_stereo_and_resample_mono_to_stereo() -> None:
    mono = np.linspace(-1.0, 1.0, 1000, dtype=np.float32)[:, np.newaxis]
    out = _ensure_stereo_and_resample(mono, orig_sr=22050, target_sr=44100, target_channels=2)
    assert out.shape == (2000, 2)
    assert out.dtype == np.float32
    assert np.allclose(out[:, 0], out[:, 1])


def test_app_config_ensure_directories(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "app_data")
    cfg.ensure_directories()
    assert cfg.cache_dir.is_dir()
    assert cfg.models_dir.is_dir()
    assert cfg.library_dir.is_dir()
    assert cfg.exports_dir.is_dir()
