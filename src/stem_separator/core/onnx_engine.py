"""Pure-NumPy + ONNX Runtime (DirectML / CPU) inference engine for HTDemucs.

Supports NVIDIA, AMD, and Intel GPUs on Windows via `DmlExecutionProvider`
with automatic fallback to `CPUExecutionProvider` — zero PyTorch required at runtime.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class OnnxModelMetadata:
    """Metadata sidecar describing an exported HTDemucs ONNX model."""

    model_name: str
    sources: tuple[str, ...]
    samplerate: int
    audio_channels: int
    segment: float
    nfft: int
    hop_length: int
    training_length: int
    freqs: int
    spec_frames: int
    cac: bool = True

    @classmethod
    def from_json(cls, path: Path) -> "OnnxModelMetadata":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("ONNX metadata JSON must be an object.")
        sources = tuple(str(s) for s in data["sources"])
        samplerate = int(data["samplerate"])
        audio_channels = int(data["audio_channels"])
        segment = float(data["segment"])
        nfft = int(data["nfft"])
        hop_length = int(data["hop_length"])
        training_length = int(data["training_length"])
        freqs = int(data["freqs"])
        spec_frames = int(data["spec_frames"])

        if not sources:
            raise ValueError("ONNX metadata must declare at least one source stem.")
        if not (8000 <= samplerate <= 192000):
            raise ValueError(f"Invalid ONNX samplerate: {samplerate}")
        if not (1 <= audio_channels <= 8):
            raise ValueError(f"Invalid ONNX audio_channels: {audio_channels}")
        if not (math.isfinite(segment) and 0.0 < segment <= 30.0):
            raise ValueError(f"Invalid ONNX segment length: {segment}")
        if not (64 <= nfft <= 16384 and nfft % 2 == 0):
            raise ValueError(f"Invalid ONNX nfft: {nfft}")
        if not (0 < hop_length <= nfft):
            raise ValueError(f"Invalid ONNX hop_length: {hop_length}")
        if not (0 < training_length <= 44100 * 30):
            raise ValueError(f"Invalid ONNX training_length: {training_length}")
        if freqs != nfft // 2 or spec_frames <= 0:
            raise ValueError(f"Invalid ONNX spectrogram shape: freqs={freqs}, frames={spec_frames}")

        return cls(
            model_name=str(data["model_name"]),
            sources=sources,
            samplerate=samplerate,
            audio_channels=audio_channels,
            segment=segment,
            nfft=nfft,
            hop_length=hop_length,
            training_length=training_length,
            freqs=freqs,
            spec_frames=spec_frames,
            cac=bool(data.get("cac", True)),
        )


def _periodic_hann(n_fft: int) -> np.ndarray:
    """Periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`."""
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(
        np.float32
    )


def htdemucs_spec_np(mix: np.ndarray, n_fft: int = 4096, hop_length: int = 1024) -> np.ndarray:
    """NumPy implementation matching `HTDemucs._spec()` and `demucs.spec.spectro()`."""
    b, c, length = mix.shape
    le = int(math.ceil(length / hop_length))
    pad = (hop_length // 2) * 3
    right_pad = pad + le * hop_length - length

    x = np.pad(mix, ((0, 0), (0, 0), (pad, right_pad)), mode="reflect")
    # Center-padded STFT (matches torch.stft(..., center=True, pad_mode='reflect'))
    half = n_fft // 2
    x = np.pad(x, ((0, 0), (0, 0), (half, half)), mode="reflect")
    flat = x.reshape(-1, x.shape[-1]).astype(np.float32, copy=False)

    win = _periodic_hann(n_fft)
    n_frames = 1 + (flat.shape[-1] - n_fft) // hop_length
    strides = (flat.strides[0], hop_length * flat.strides[1], flat.strides[1])
    frames = np.lib.stride_tricks.as_strided(
        flat,
        shape=(flat.shape[0], n_frames, n_fft),
        strides=strides,
    )
    windowed = frames * win[np.newaxis, np.newaxis, :]
    z = np.fft.rfft(windowed, axis=-1) / math.sqrt(float(n_fft))
    # -> (B, C, n_fft//2 + 1, n_frames)
    z = z.transpose(0, 2, 1).reshape(b, c, n_fft // 2 + 1, n_frames)
    # Match HTDemucs._spec(): drop Nyquist bin and trim 2 frames on left
    z = z[..., :-1, 2 : 2 + le]
    return z.astype(np.complex64, copy=False)


def htdemucs_magnitude_np(z: np.ndarray) -> np.ndarray:
    """Convert complex spectrogram `(B, C, Fq, T)` to CaC real tensor `(B, C*2, Fq, T)`."""
    b, c, fq, t = z.shape
    stacked = np.stack((z.real, z.imag), axis=2)  # (B, C, 2, Fq, T)
    return np.ascontiguousarray(stacked.reshape(b, c * 2, fq, t), dtype=np.float32)


def htdemucs_mask_cac_np(x: np.ndarray) -> np.ndarray:
    """Convert real CaC output `(B, S, C*2, Fq, T)` back to complex `(B, S, C, Fq, T)`."""
    b, s, c2, fq, t = x.shape
    c = c2 // 2
    reshaped = x.reshape(b, s, c, 2, fq, t)
    return (reshaped[:, :, :, 0, :, :] + 1j * reshaped[:, :, :, 1, :, :]).astype(
        np.complex64, copy=False
    )


def htdemucs_ispec_np(
    z: np.ndarray,
    length: int,
    hop_length: int = 1024,
) -> np.ndarray:
    """NumPy implementation matching `HTDemucs._ispec()` and `demucs.spec.ispectro()`."""
    *other, freqs, frames = z.shape
    # Pad freq (+1 Nyquist zero) and time (+2 left, +2 right zeros)
    pad_spec = np.pad(
        z,
        (*[(0, 0) for _ in other], (0, 1), (2, 2)),
        mode="constant",
    )
    n_fft = 2 * (freqs + 1) - 2
    n_frames = frames + 4
    flat = pad_spec.reshape(-1, freqs + 1, n_frames)

    win = _periodic_hann(n_fft)
    win_sq = win * win
    pad = (hop_length // 2) * 3
    target_le = hop_length * int(math.ceil(length / hop_length)) + 2 * pad
    expected_len = n_fft + (n_frames - 1) * hop_length

    # Inverse rfft scaled by sqrt(n_fft) matching torch.istft(normalized=True)
    time_frames = np.fft.irfft(flat.transpose(0, 2, 1), n=n_fft, axis=-1) * math.sqrt(float(n_fft))
    time_frames = (time_frames * win[np.newaxis, np.newaxis, :]).astype(np.float32, copy=False)

    out_buf = np.zeros((flat.shape[0], expected_len), dtype=np.float32)
    win_sum = np.zeros(expected_len, dtype=np.float32)
    for idx in range(n_frames):
        pos = idx * hop_length
        out_buf[:, pos : pos + n_fft] += time_frames[:, idx, :]
        win_sum[pos : pos + n_fft] += win_sq

    half = n_fft // 2
    out_buf = out_buf[:, half : half + target_le]
    win_sum = win_sum[half : half + target_le]
    win_safe = np.maximum(win_sum, 1e-11)
    out_buf /= win_safe[np.newaxis, :]

    # Trim outer HTDemucs reflect pad
    out_buf = out_buf[:, pad : pad + length]
    return out_buf.reshape(*other, length).astype(np.float32, copy=False)


def _available_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        return list(ort.get_available_providers())
    except Exception:
        return []


def create_onnx_session(
    onnx_path: Path,
    prefer_dml: bool = True,
) -> tuple[object, str]:
    """Create an ONNX Runtime session using DirectML if available, else CPU.

    Returns `(session, active_provider_name)`.
    """
    import onnxruntime as ort  # type: ignore[import-untyped]

    available = list(ort.get_available_providers())
    if prefer_dml and "DmlExecutionProvider" in available:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # DirectML works best with sequential execution and disabled memory pattern reuse
    if providers[0] == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    active = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    return session, active


def _run_chunk(
    session: object,
    chunk_mix: np.ndarray,
    meta: OnnxModelMetadata,
) -> np.ndarray:
    """Run one padded chunk `(1, C, training_length)` through ONNX + NumPy iSTFT."""
    z = htdemucs_spec_np(chunk_mix, n_fft=meta.nfft, hop_length=meta.hop_length)
    mag = htdemucs_magnitude_np(z)
    mix_in = np.ascontiguousarray(chunk_mix, dtype=np.float32)

    x_out, xt_out = session.run(  # type: ignore[attr-defined]
        ["x", "xt"],
        {"mix": mix_in, "mag": mag},
    )
    zout = htdemucs_mask_cac_np(np.asarray(x_out, dtype=np.float32))
    spec_wav = htdemucs_ispec_np(zout, length=meta.training_length, hop_length=meta.hop_length)
    return (np.asarray(xt_out, dtype=np.float32) + spec_wav).astype(np.float32, copy=False)


def separate_audio_onnx(
    input_wav: Path,
    output_dir: Path,
    onnx_path: Path,
    meta_path: Path,
    two_stems: Optional[str] = None,
    overlap: float = 0.25,
    transition_power: float = 1.0,
    prefer_dml: bool = True,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[float, float, str], None]] = None,
) -> tuple[dict[str, Path], str]:
    """Separate an audio file into WAV stems using ONNX Runtime (DirectML / CPU).

    Returns `(stems_dict, active_provider_name)`.
    """
    import soundfile as sf  # type: ignore[import-untyped]

    start = time.monotonic()
    meta = OnnxModelMetadata.from_json(meta_path)
    data, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
    if sr != meta.samplerate:
        raise ValueError(
            f"Sample rate mismatch for ONNX separation: expected {meta.samplerate}, got {sr}."
        )
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > meta.audio_channels:
        data = data[:, : meta.audio_channels]

    # (1, C, total_len)
    mix = np.ascontiguousarray(data.T[np.newaxis, :, :], dtype=np.float32)
    total_len = mix.shape[-1]
    seg_len = meta.training_length
    stride = max(1, int((1.0 - overlap) * seg_len))
    offsets = list(range(0, total_len, stride))

    # Triangular overlap-add window matching demucs.apply.apply_model()
    half = seg_len // 2
    weight = np.concatenate(
        [
            np.arange(1, half + 1, dtype=np.float32),
            np.arange(seg_len - half, 0, -1, dtype=np.float32),
        ]
    )
    weight = (weight / float(weight.max())) ** float(transition_power)

    session, active_provider = create_onnx_session(onnx_path, prefer_dml=prefer_dml)
    provider_label = "DirectML GPU" if active_provider == "DmlExecutionProvider" else "CPU"
    if on_progress:
        on_progress(5.0, time.monotonic() - start, f"Loaded ONNX model on {provider_label}...")

    num_sources = len(meta.sources)
    out = np.zeros((1, num_sources, meta.audio_channels, total_len), dtype=np.float32)
    sum_weight = np.zeros(total_len, dtype=np.float32)

    for idx, offset in enumerate(offsets):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Stem separation was cancelled.")

        chunk_len = min(seg_len, total_len - offset)
        delta = seg_len - chunk_len
        start_idx = offset - delta // 2
        end_idx = start_idx + seg_len
        correct_start = max(0, start_idx)
        correct_end = min(total_len, end_idx)
        pad_left = correct_start - start_idx
        pad_right = end_idx - correct_end

        slice_mix = mix[:, :, correct_start:correct_end]
        if pad_left > 0 or pad_right > 0:
            padded_mix = np.pad(slice_mix, ((0, 0), (0, 0), (pad_left, pad_right)), mode="constant")
        else:
            padded_mix = slice_mix

        chunk_out = _run_chunk(session, padded_mix, meta)
        # center_trim back to chunk_len
        if chunk_out.shape[-1] > chunk_len:
            trim_delta = chunk_out.shape[-1] - chunk_len
            chunk_out = chunk_out[:, :, :, trim_delta // 2 : trim_delta // 2 + chunk_len]

        w_slice = weight[:chunk_len]
        out[:, :, :, offset : offset + chunk_len] += chunk_out * w_slice[None, None, None, :]
        sum_weight[offset : offset + chunk_len] += w_slice

        if on_progress:
            pct = 8.0 + 84.0 * ((idx + 1) / max(1, len(offsets)))
            on_progress(
                pct,
                time.monotonic() - start,
                f"Separating segment {idx + 1}/{len(offsets)} on {provider_label}...",
            )

    out /= np.maximum(sum_weight, 1e-11)[None, None, None, :]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stems_map: dict[str, np.ndarray] = {
        name: np.ascontiguousarray(out[0, s_idx].T, dtype=np.float32)
        for s_idx, name in enumerate(meta.sources)
    }

    written: dict[str, Path] = {}
    if two_stems and two_stems in stems_map:
        target = stems_map[two_stems]
        residual = np.ascontiguousarray(data - target, dtype=np.float32)
        for stem_name, arr in ((two_stems, target), (f"no_{two_stems}", residual)):
            dest = output_dir / f"{stem_name}.wav"
            sf.write(str(dest), np.clip(arr, -1.0, 1.0), meta.samplerate, subtype="PCM_24")
            written[stem_name] = dest
    else:
        for stem_name, arr in stems_map.items():
            dest = output_dir / f"{stem_name}.wav"
            sf.write(str(dest), np.clip(arr, -1.0, 1.0), meta.samplerate, subtype="PCM_24")
            written[stem_name] = dest

    if on_progress:
        on_progress(95.0, time.monotonic() - start, "Saving separated stems...")
    return written, active_provider
