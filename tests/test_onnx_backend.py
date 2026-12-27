"""Unit & integration tests for Option A ONNX Runtime + DirectML universal GPU backend."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from stem_separator.config import AppConfig
from stem_separator.core.hardware import (
    ComputeDevice,
    detect_compute_device,
    is_directml_available,
    recommend_segment_seconds,
)
from stem_separator.core.onnx_engine import (
    OnnxModelMetadata,
    htdemucs_ispec_np,
    htdemucs_magnitude_np,
    htdemucs_mask_cac_np,
    htdemucs_spec_np,
    separate_audio_onnx,
)
from stem_separator.core.onnx_export import compute_snr_db
from stem_separator.core.separator import SeparationCancelledError, SeparationError, StemSeparator
from stem_separator.models.presets import find_onnx_model


def test_directml_hardware_detection_and_segment() -> None:
    assert recommend_segment_seconds("directml", None) == 7
    dev = ComputeDevice(device="directml", name="DirectML (DX12)", backend="DirectML")
    assert dev.is_gpu is True
    assert dev.badge_label == "GPU: DirectML (DX12)"

    # When prefer_directml=True and DirectML is present, selects directml immediately
    with patch("stem_separator.core.hardware.is_directml_available", return_value=True):
        picked = detect_compute_device(prefer_gpu=True, prefer_directml=True)
        assert picked.device == "directml"
        assert picked.backend == "DirectML"

    # When prefer_gpu=False, always CPU
    cpu_dev = detect_compute_device(prefer_gpu=False, prefer_directml=True)
    assert cpu_dev.device == "cpu"


def test_detect_falls_back_to_directml_when_cuda_absent() -> None:
    with (
        patch.dict("sys.modules", {"torch": None}),
        patch("stem_separator.core.hardware.is_directml_available", return_value=True),
    ):
        dev = detect_compute_device(prefer_gpu=True, prefer_directml=False)
        assert dev.device == "directml"
        assert dev.is_gpu is True


def test_find_onnx_model_requires_both_files_and_blocks_traversal(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "htdemucs.onnx").write_bytes(b"fake")
    assert find_onnx_model("htdemucs", tmp_path) is None  # missing .json sidecar

    (onnx_dir / "htdemucs.json").write_text("{}", encoding="utf-8")
    pair = find_onnx_model("htdemucs", tmp_path)
    assert pair is not None
    assert pair[0].name == "htdemucs.onnx"
    assert pair[1].name == "htdemucs.json"

    # Path traversal rejected
    assert find_onnx_model("../htdemucs", tmp_path) is None
    assert find_onnx_model(r"..\..\evil", tmp_path) is None


def test_numpy_stft_istft_roundtrip_and_cac_conversion() -> None:
    n_fft = 4096
    hop = 1024
    length = 44100
    t = np.linspace(0.0, 1.0, length, endpoint=False, dtype=np.float32)
    tone = 0.2 * (
        np.sin(2.0 * np.pi * 220.0 * t)
        + np.sin(2.0 * np.pi * 440.0 * t)
        + np.sin(2.0 * np.pi * 1760.0 * t)
    )
    x = np.stack([tone, tone], axis=0)[np.newaxis, :, :].astype(np.float32)

    z = htdemucs_spec_np(x, n_fft=n_fft, hop_length=hop)
    assert z.shape == (1, 2, n_fft // 2, math.ceil(length / hop))

    mag = htdemucs_magnitude_np(z)
    assert mag.shape == (1, 4, n_fft // 2, math.ceil(length / hop))

    z_back = htdemucs_mask_cac_np(mag[:, np.newaxis, ...])[0]
    assert np.allclose(z_back, z, atol=1e-6)

    rec = htdemucs_ispec_np(z, length=length, hop_length=hop)
    assert rec.shape == x.shape
    # Check interior away from reflect-pad edges (matches HTDemucs exact STFT/iSTFT)
    snr = compute_snr_db(x[..., 2048:-2048], rec[..., 2048:-2048])
    assert snr > 90.0


def test_separator_routes_onnx_with_dml_to_cpu_fallback(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.ensure_directories()
    onnx_dir = cfg.models_dir / "onnx"
    onnx_dir.mkdir(parents=True)
    onnx_p = onnx_dir / "htdemucs.onnx"
    meta_p = onnx_dir / "htdemucs.json"
    onnx_p.write_bytes(b"fake")
    meta_p.write_text(
        json.dumps(
            {
                "model_name": "htdemucs",
                "sources": ["drums", "bass", "other", "vocals"],
                "samplerate": 44100,
                "audio_channels": 2,
                "segment": 7.8,
                "nfft": 4096,
                "hop_length": 1024,
                "training_length": 343980,
                "freqs": 2048,
                "spec_frames": 336,
                "cac": True,
            }
        ),
        encoding="utf-8",
    )

    in_wav = tmp_path / "in.wav"
    sf.write(str(in_wav), np.zeros((1024, 2), dtype=np.float32), 44100)

    calls: list[bool] = []

    def fake_sep(**kwargs):
        calls.append(kwargs["prefer_dml"])
        if kwargs["prefer_dml"]:
            raise RuntimeError("Simulated DirectML failure")
        out_dir = kwargs["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        stems = {}
        for name in ("drums", "bass", "other", "vocals"):
            p = out_dir / f"{name}.wav"
            sf.write(str(p), np.zeros((1024, 2), dtype=np.float32), 44100)
            stems[name] = p
        return stems, "CPUExecutionProvider"

    sep = StemSeparator(
        config=cfg,
        device=ComputeDevice(device="directml", name="DirectML (DX12)", backend="DirectML"),
    )
    with (
        patch("stem_separator.core.separator.is_onnxruntime_available", return_value=True),
        patch("stem_separator.core.separator.is_directml_available", return_value=True),
        patch("stem_separator.core.onnx_engine.separate_audio_onnx", side_effect=fake_sep),
    ):
        res = sep.separate(in_wav, output_dir=tmp_path / "out", preset_key="4-stem")

    assert calls == [True, False]
    assert res.device.device == "cpu"
    assert set(res.stems.keys()) == {"drums", "bass", "other", "vocals"}


def test_separator_force_onnx_missing_model_raises(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.ensure_directories()
    in_wav = tmp_path / "in.wav"
    sf.write(str(in_wav), np.zeros((100, 2), dtype=np.float32), 44100)
    sep = StemSeparator(
        config=cfg,
        device=ComputeDevice(device="cpu", name="4 threads", backend="CPU"),
    )
    with patch("stem_separator.core.separator.is_onnxruntime_available", return_value=True):
        with pytest.raises(SeparationError, match="ONNX model"):
            sep.separate(in_wav, output_dir=tmp_path / "out", use_onnx=True)


def test_onnx_cancellation_raises_cleanly(tmp_path: Path) -> None:
    import threading

    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.ensure_directories()
    onnx_dir = cfg.models_dir / "onnx"
    onnx_dir.mkdir(parents=True)
    onnx_p = onnx_dir / "htdemucs.onnx"
    meta_p = onnx_dir / "htdemucs.json"
    onnx_p.write_bytes(b"fake")
    meta_p.write_text(
        json.dumps(
            {
                "model_name": "htdemucs",
                "sources": ["drums", "bass", "other", "vocals"],
                "samplerate": 44100,
                "audio_channels": 2,
                "segment": 0.1,
                "nfft": 4096,
                "hop_length": 1024,
                "training_length": 4410,
                "freqs": 2048,
                "spec_frames": 5,
                "cac": True,
            }
        ),
        encoding="utf-8",
    )
    in_wav = tmp_path / "in.wav"
    sf.write(str(in_wav), np.zeros((4410, 2), dtype=np.float32), 44100)

    ev = threading.Event()
    ev.set()

    class DummySession:
        pass

    with (
        patch("stem_separator.core.onnx_engine.create_onnx_session", return_value=(DummySession(), "CPUExecutionProvider")),
        pytest.raises(InterruptedError, match="cancelled"),
    ):
        separate_audio_onnx(in_wav, tmp_path / "out", onnx_p, meta_p, cancel_event=ev)


def test_onnx_metadata_rejects_invalid_bounds(tmp_path: Path) -> None:
    bad_cases = [
        {"hop_length": 0},
        {"audio_channels": 32},
        {"nfft": 4095},
        {"training_length": 44100 * 60},
        {"sources": []},
        {"samplerate": 100},
        {"freqs": 1024},
        {"spec_frames": 0},
        {"segment": -1.0},
    ]
    base = {
        "model_name": "htdemucs",
        "sources": ["drums", "bass", "other", "vocals"],
        "samplerate": 44100,
        "audio_channels": 2,
        "segment": 7.8,
        "nfft": 4096,
        "hop_length": 1024,
        "training_length": 343980,
        "freqs": 2048,
        "spec_frames": 336,
        "cac": True,
    }
    for override in bad_cases:
        p = tmp_path / "bad.json"
        p.write_text(json.dumps({**base, **override}), encoding="utf-8")
        with pytest.raises(ValueError):
            OnnxModelMetadata.from_json(p)


def test_real_htdemucs_onnx_metadata_and_directml_available() -> None:
    assert is_directml_available() is True
    repo_onnx = Path(__file__).resolve().parents[1] / "models_weights" / "onnx"
    meta_p = repo_onnx / "htdemucs.json"
    if not meta_p.exists():
        pytest.skip("Exported htdemucs.onnx not present in models_weights/onnx")
    meta = OnnxModelMetadata.from_json(meta_p)
    assert meta.sources == ("drums", "bass", "other", "vocals")
    assert meta.samplerate == 44100
    assert meta.training_length > 0
