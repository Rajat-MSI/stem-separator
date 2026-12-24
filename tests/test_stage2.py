"""Unit tests for Stage 2 hardware detection, presets, and separator command building."""

from __future__ import annotations

from pathlib import Path

import pytest

from stem_separator.config import AppConfig
from stem_separator.core.hardware import (
    ComputeDevice,
    detect_compute_device,
    recommend_segment_seconds,
)
from stem_separator.core.separator import (
    SeparationError,
    StemSeparator,
    build_demucs_command,
)
from stem_separator.models.presets import (
    DEFAULT_PRESET_KEY,
    PRESETS,
    get_preset,
    list_local_weights,
)


def test_detect_compute_device_cpu_when_gpu_disabled() -> None:
    dev = detect_compute_device(prefer_gpu=False)
    assert dev.device == "cpu"
    assert dev.backend == "CPU"
    assert dev.is_gpu is False
    assert dev.badge_label.startswith("CPU (")


def test_recommend_segment_seconds_tiers() -> None:
    assert recommend_segment_seconds("cuda", 4096) == 5
    assert recommend_segment_seconds("cuda", 8192) == 7
    assert recommend_segment_seconds("cuda", 12288) is None
    assert recommend_segment_seconds("mps", None) == 7
    assert recommend_segment_seconds("cpu", None) == 7


def test_presets_have_expected_stems() -> None:
    assert DEFAULT_PRESET_KEY == "4-stem"
    assert set(PRESETS.keys()) == {"2-stem", "4-stem", "6-stem"}
    assert get_preset("2-stem").two_stems == "vocals"
    assert "guitar" in get_preset("6-stem").stems
    assert "piano" in get_preset("6-stem").stems
    with pytest.raises(KeyError, match="Unknown preset"):
        get_preset("99-stem")


def test_list_local_weights_filters_extensions(tmp_path: Path) -> None:
    (tmp_path / "htdemucs.th").write_bytes(b"fake")
    (tmp_path / "model.onnx").write_bytes(b"fake")
    (tmp_path / "readme.txt").write_text("ignore", encoding="utf-8")
    weights = list_local_weights(tmp_path)
    names = [p.name for p in weights]
    assert names == ["htdemucs.th", "model.onnx"]


def test_build_demucs_command_includes_segment_and_two_stems(tmp_path: Path) -> None:
    device = ComputeDevice(
        device="cuda",
        name="GTX 1650",
        backend="CUDA",
        vram_mb=4096,
        recommended_segment=5,
    )
    cmd = build_demucs_command(
        input_wav=tmp_path / "song.wav",
        output_root=tmp_path / "out",
        preset=get_preset("2-stem"),
        device=device,
        python_executable="python",
    )
    assert "-n" in cmd and "htdemucs" in cmd
    assert "-d" in cmd and "cuda" in cmd
    assert "--two-stems" in cmd and "vocals" in cmd
    assert "--segment" in cmd and "5" in cmd


def test_separator_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data")
    sep = StemSeparator(config=cfg, device=detect_compute_device(prefer_gpu=False))
    with pytest.raises(SeparationError, match="Input audio file not found"):
        sep.separate(tmp_path / "missing.wav", output_dir=tmp_path / "out")
