"""Automatic GPU preference / CPU fallback hardware detection (SRS FR-2.2, FR-2.4)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ComputeDevice:
    """Detected compute device and recommended inference settings."""

    device: str  # "cuda", "mps", "directml", or "cpu"
    name: str
    backend: str  # "CUDA", "MPS", "DirectML", or "CPU"
    vram_mb: Optional[int] = None
    recommended_segment: Optional[int] = None

    @property
    def is_gpu(self) -> bool:
        return self.device in {"cuda", "mps", "directml"}

    @property
    def badge_label(self) -> str:
        """Short status badge label for the UI (SRS FR-2.4)."""
        if self.is_gpu:
            return f"GPU: {self.name}"
        return f"CPU ({self.name})"


def is_directml_available() -> bool:
    """Return True if ONNX Runtime is installed with DirectML (DX12) GPU support."""
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def is_onnxruntime_available() -> bool:
    """Return True if ONNX Runtime is importable."""
    try:
        import onnxruntime  # type: ignore[import-untyped]  # noqa: F401

        return True
    except Exception:
        return False


def recommend_segment_seconds(device: str, vram_mb: Optional[int]) -> Optional[int]:
    """Choose a safe inference segment length (seconds) to avoid OOM crashes."""
    if device == "cuda" and vram_mb is not None:
        if vram_mb <= 4500:
            return 5  # Safe for 4 GB GPUs (e.g. GTX 1650)
        if vram_mb <= 8500:
            return 7  # Safe for 6-8 GB GPUs
        return None  # Use model default
    if device in {"mps", "directml"}:
        return 7
    # CPU fallback: moderate segment keeps RAM bounded
    return 7


def detect_compute_device(
    prefer_gpu: bool = True,
    prefer_directml: bool = False,
) -> ComputeDevice:
    """Detect the best available compute device (DirectML / CUDA -> MPS -> CPU).

    When `prefer_directml=True` (universal ONNX path), DirectML is checked first
    so NVIDIA, AMD, and Intel DX12 GPUs all run through one unified backend.
    Otherwise, checks CUDA -> MPS -> DirectML -> CPU.
    """
    if prefer_gpu:
        if prefer_directml and is_directml_available():
            return ComputeDevice(
                device="directml",
                name="DirectML (DX12)",
                backend="DirectML",
                vram_mb=None,
                recommended_segment=recommend_segment_seconds("directml", None),
            )

        try:
            import torch  # type: ignore[import-untyped]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_mb = int(props.total_memory // (1024 * 1024))
                return ComputeDevice(
                    device="cuda",
                    name=props.name,
                    backend="CUDA",
                    vram_mb=vram_mb,
                    recommended_segment=recommend_segment_seconds("cuda", vram_mb),
                )

            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return ComputeDevice(
                    device="mps",
                    name="Apple Silicon (MPS)",
                    backend="MPS",
                    vram_mb=None,
                    recommended_segment=recommend_segment_seconds("mps", None),
                )
        except Exception:
            pass

        if is_directml_available():
            return ComputeDevice(
                device="directml",
                name="DirectML (DX12)",
                backend="DirectML",
                vram_mb=None,
                recommended_segment=recommend_segment_seconds("directml", None),
            )

    cpu_count = os.cpu_count() or 1
    return ComputeDevice(
        device="cpu",
        name=f"{cpu_count} threads",
        backend="CPU",
        vram_mb=None,
        recommended_segment=recommend_segment_seconds("cpu", None),
    )


def clear_device_cache(device: str) -> None:
    """Release cached GPU memory after a separation job."""
    if device != "cuda":
        return
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
