"""Security regression tests covering HIGH, MEDIUM, and LOW audit findings."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from stem_separator.audio.exporter import (
    ExportError,
    export_all_stems,
    export_audio_array,
    resolve_safe_child_path,
    sanitize_filename_component,
)
from stem_separator.audio.ingestion import (
    AudioDecodeError,
    AudioIngestionError,
    FFMPEG_TIMEOUT_SECONDS,
    FileSizeLimitExceededError,
    _decode_with_ffmpeg,
    probe_duration,
    validate_safe_media_path,
    validate_source_file,
)
from stem_separator.config import AppConfig
from stem_separator.core.hardware import ComputeDevice
from stem_separator.core.separator import StemSeparator
from stem_separator.models.presets import is_safe_weight_format, list_local_weights


def test_sanitize_filename_blocks_traversal_and_reserved_names() -> None:
    assert ".." not in sanitize_filename_component(r"..\..\Windows\Temp")
    assert "/" not in sanitize_filename_component("../../etc/passwd")
    assert "\\" not in sanitize_filename_component(r"a\b\c")
    assert sanitize_filename_component("CON") == "_CON"
    assert sanitize_filename_component("nul.mp3") == "_nul.mp3"
    assert sanitize_filename_component("COM1") == "_COM1"
    assert sanitize_filename_component("...   ") == "track"
    assert not sanitize_filename_component("-option").startswith("-")
    assert "\x00" not in sanitize_filename_component("song\x00name")


def test_resolve_safe_child_path_stays_inside_base(tmp_path: Path) -> None:
    base = tmp_path / "exports"
    base.mkdir()
    for malicious in (r"..\..\evil", "../../escape", "NUL", "..", "", "-cmd"):
        resolved = resolve_safe_child_path(base, malicious, fallback="track")
        assert resolved.is_relative_to(base.resolve())
        assert resolved != base.resolve()


def test_export_all_stems_sanitizes_traversal_stem_keys(tmp_path: Path) -> None:
    src = tmp_path / "vocals.wav"
    sf.write(str(src), np.zeros((100, 2), dtype=np.float32), 44100)
    out_dir = tmp_path / "out"
    exported = export_all_stems({r"..\..\evil": src}, out_dir, fmt="wav16")
    out_path = exported[r"..\..\evil"]
    assert out_path.exists()
    assert out_path.resolve().is_relative_to(out_dir.resolve())


def test_validate_safe_media_path_rejects_null_byte(tmp_path: Path) -> None:
    with pytest.raises((AudioIngestionError, ValueError)):
        validate_safe_media_path(tmp_path / "bad\x00.mp3")


def test_validate_source_file_enforces_size_limit(tmp_path: Path) -> None:
    big = tmp_path / "big.wav"
    big.write_bytes(b"0" * 2048)
    with pytest.raises(FileSizeLimitExceededError, match="exceeds"):
        validate_source_file(big, max_file_bytes=1024)


def test_ffmpeg_decode_uses_protocol_whitelist_duration_cap_and_timeout(tmp_path: Path) -> None:
    src = tmp_path / "-leading_dash.mp3"
    src.write_bytes(b"fake")
    out = tmp_path / "out.wav"
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        out.write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch("stem_separator.audio.ingestion.find_ffmpeg", return_value="ffmpeg"),
        patch("stem_separator.audio.ingestion.subprocess.run", side_effect=fake_run),
    ):
        _decode_with_ffmpeg(src, out, 44100, 2, max_duration_seconds=480.0)

    cmd = captured["cmd"]
    kwargs = captured["kwargs"]
    assert "-protocol_whitelist" in cmd and "file,pipe" in cmd
    assert "-t" in cmd and "481.000" in cmd
    assert kwargs["timeout"] == FFMPEG_TIMEOUT_SECONDS
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    # Absolute resolved path never begins with '-'
    in_arg = cmd[cmd.index("-i") + 1]
    assert not in_arg.startswith("-")


def test_ffmpeg_decode_timeout_raises_clean_error(tmp_path: Path) -> None:
    src = tmp_path / "hang.mp3"
    src.write_bytes(b"fake")
    out = tmp_path / "out.wav"
    with (
        patch("stem_separator.audio.ingestion.find_ffmpeg", return_value="ffmpeg"),
        patch(
            "stem_separator.audio.ingestion.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffmpeg", FFMPEG_TIMEOUT_SECONDS),
        ),
    ):
        with pytest.raises(AudioDecodeError, match="timed out"):
            _decode_with_ffmpeg(src, out, 44100, 2)


def test_mp3_export_uses_unique_temp_file_utf8_whitelist_and_timeout(tmp_path: Path) -> None:
    audio = np.zeros((256, 2), dtype=np.float32)
    out = tmp_path / "song.mp3"
    # Pre-create the old predictable temp filename to prove it is never touched
    old_predictable = tmp_path / "song.export_tmp.wav"
    old_predictable.write_bytes(b"KEEP_ME")
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        out.write_bytes(b"ID3")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch("stem_separator.audio.exporter.find_ffmpeg", return_value="ffmpeg"),
        patch("stem_separator.audio.exporter.subprocess.run", side_effect=fake_run),
    ):
        result = export_audio_array(audio, out, sample_rate=44100, fmt="mp3")

    assert result == out
    assert old_predictable.read_bytes() == b"KEEP_ME"
    cmd = captured["cmd"]
    kwargs = captured["kwargs"]
    temp_in = Path(cmd[cmd.index("-i") + 1])
    assert temp_in != old_predictable
    assert not temp_in.exists()  # cleaned up after export
    assert "-protocol_whitelist" in cmd and "file,pipe" in cmd
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["timeout"] == FFMPEG_TIMEOUT_SECONDS


def test_mp3_export_timeout_cleans_up_and_raises(tmp_path: Path) -> None:
    audio = np.zeros((256, 2), dtype=np.float32)
    out = tmp_path / "timeout_song.mp3"
    with (
        patch("stem_separator.audio.exporter.find_ffmpeg", return_value="ffmpeg"),
        patch(
            "stem_separator.audio.exporter.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffmpeg", FFMPEG_TIMEOUT_SECONDS),
        ),
    ):
        with pytest.raises(ExportError, match="timed out"):
            export_audio_array(audio, out, sample_rate=44100, fmt="mp3")
    # Ensure no leftover temp wav files remain
    assert list(tmp_path.glob("*.wav")) == []


def test_probe_duration_rejects_non_finite_values(tmp_path: Path) -> None:
    fake = tmp_path / "weird.mp3"
    fake.write_bytes(b"fake")
    with (
        patch("stem_separator.audio.ingestion.find_ffprobe", return_value="ffprobe"),
        patch(
            "stem_separator.audio.ingestion.subprocess.run",
            return_value=subprocess.CompletedProcess(["ffprobe"], 0, stdout="nan\n", stderr=""),
        ),
    ):
        assert probe_duration(fake) is None


def test_safe_weight_format_and_filtering(tmp_path: Path) -> None:
    safe_a = tmp_path / "model.safetensors"
    safe_b = tmp_path / "model.onnx"
    unsafe_a = tmp_path / "model.pt"
    unsafe_b = tmp_path / "model.pth"
    for p in (safe_a, safe_b, unsafe_a, unsafe_b):
        p.write_bytes(b"data")

    assert is_safe_weight_format(safe_a) is True
    assert is_safe_weight_format(safe_b) is True
    assert is_safe_weight_format(unsafe_a) is False
    assert is_safe_weight_format(unsafe_b) is False
    assert [p.name for p in list_local_weights(tmp_path, safe_only=True)] == [
        "model.onnx",
        "model.safetensors",
    ]


def test_separator_hf_hub_cache_defaults_to_config_models_dir(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.ensure_directories()
    wav = tmp_path / "in.wav"
    sf.write(str(wav), np.zeros((100, 2), dtype=np.float32), 44100)
    sep = StemSeparator(
        config=cfg,
        device=ComputeDevice(device="cpu", name="4 threads", backend="CPU"),
    )
    captured_env: dict[str, str] = {}

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            captured_env.update(kwargs["env"])
            self.stdout = iter([])

        def wait(self, timeout=None):
            return 1  # fail fast after env capture

    with (
        patch.dict("os.environ", {}, clear=True),
        patch("stem_separator.core.separator.subprocess.Popen", side_effect=FakeProc),
    ):
        with pytest.raises(Exception):
            sep.separate(wav, output_dir=tmp_path / "out")

    assert captured_env["HF_HUB_CACHE"] == str(cfg.models_dir)
    assert r"D:\huggingface\hub\models" not in captured_env["HF_HUB_CACHE"]
