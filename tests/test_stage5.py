"""Unit tests for Stage 5 audio export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stem_separator.audio.exporter import (
    ExportError,
    export_all_stems,
    export_audio_array,
    export_mixed_track,
)
from stem_separator.audio.mixer import MultiTrackMixer


def test_export_wav16_wav24_and_flac(tmp_path: Path) -> None:
    audio = np.full((1000, 2), 0.25, dtype=np.float32)

    for fmt, ext in (("wav16", ".wav"), ("wav24", ".wav"), ("flac", ".flac")):
        out = export_audio_array(audio, tmp_path / f"out_{fmt}", sample_rate=44100, fmt=fmt)
        assert out.exists()
        assert out.suffix == ext
        read_back, sr = sf.read(str(out), dtype="float32", always_2d=True)
        assert sr == 44100
        assert read_back.shape == audio.shape
        assert np.allclose(read_back, audio, atol=1e-3)


def test_export_mixed_track(tmp_path: Path) -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("vocals", np.full((500, 2), 0.2, dtype=np.float32))
    mixer.load_stem("drums", np.full((500, 2), 0.3, dtype=np.float32))
    mixer.set_mute("drums", True)

    out = export_mixed_track(mixer, tmp_path / "mix", fmt="wav24")
    assert out.exists()
    data, _ = sf.read(str(out), dtype="float32", always_2d=True)
    assert np.allclose(data, 0.2, atol=1e-3)


def test_export_all_stems(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    vocals = src_dir / "vocals.wav"
    sf.write(str(vocals), np.full((256, 2), 0.1, dtype=np.float32), 44100)

    exported = export_all_stems({"vocals": vocals}, tmp_path / "exports", fmt="flac")
    assert "vocals" in exported
    assert exported["vocals"].exists()
    assert exported["vocals"].suffix == ".flac"


def test_export_invalid_format_raises(tmp_path: Path) -> None:
    audio = np.zeros((100, 2), dtype=np.float32)
    with pytest.raises(ExportError, match="Unsupported export format"):
        export_audio_array(audio, tmp_path / "bad", fmt="midi")
