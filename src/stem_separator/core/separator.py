"""Offline AI stem separation engine wrapping Demucs (SRS FR-2.1 to FR-2.4)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

_TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")

from stem_separator.config import AppConfig
from stem_separator.core.hardware import (
    ComputeDevice,
    clear_device_cache,
    detect_compute_device,
    is_directml_available,
    is_onnxruntime_available,
)
from stem_separator.models.presets import (
    DEFAULT_PRESET_KEY,
    SeparationPreset,
    find_onnx_model,
    get_preset,
)


class SeparationError(Exception):
    """Raised when stem separation fails."""


class SeparationCancelledError(SeparationError):
    """Raised when the user cancels an active separation job."""


@dataclass(frozen=True)
class SeparationProgress:
    """Progress snapshot reported during stem separation."""

    percent: float  # 0.0 to 100.0
    elapsed_seconds: float
    eta_seconds: Optional[float]
    message: str


@dataclass(frozen=True)
class SeparationResult:
    """Paths and metadata produced by a completed separation job."""

    preset_key: str
    model_name: str
    device: ComputeDevice
    output_dir: Path
    stems: dict[str, Path]
    elapsed_seconds: float


ProgressCallback = Callable[[SeparationProgress], None]


def build_demucs_command(
    input_wav: Path,
    output_root: Path,
    preset: SeparationPreset,
    device: ComputeDevice,
    python_executable: Optional[str] = None,
) -> list[str]:
    """Build the CLI command for running Demucs offline in a subprocess."""
    cmd = [
        python_executable or sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        preset.model_name,
        "-d",
        device.device,
        "-o",
        str(output_root),
    ]
    if preset.two_stems:
        cmd.extend(["--two-stems", preset.two_stems])
    if device.recommended_segment is not None:
        cmd.extend(["--segment", str(device.recommended_segment)])
    cmd.append(str(input_wav))
    return cmd


class StemSeparator:
    """Runs open-source Demucs stem separation on a worker process with cancellation."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        device: Optional[ComputeDevice] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.device = device or detect_compute_device()
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation of the currently running separation job."""
        self._cancel_event.set()

    def reset_cancel(self) -> None:
        """Clear cancellation state before starting a new job."""
        self._cancel_event.clear()

    def _separate_onnx(
        self,
        input_path: Path,
        target_root: Path,
        preset: SeparationPreset,
        onnx_path: Path,
        meta_path: Path,
        on_progress: Optional[ProgressCallback] = None,
    ) -> SeparationResult:
        """Run universal ONNX Runtime (DirectML GPU -> CPU fallback) separation."""
        from stem_separator.core.onnx_engine import separate_audio_onnx

        stem_dir = target_root / preset.model_name / input_path.stem
        start = time.monotonic()
        prefer_dml = self.device.device != "cpu" and is_directml_available()

        def _emit(pct: float, elapsed: float, msg: str) -> None:
            if on_progress:
                on_progress(SeparationProgress(pct, elapsed, None, msg))

        try:
            stems, active_provider = separate_audio_onnx(
                input_wav=input_path,
                output_dir=stem_dir,
                onnx_path=onnx_path,
                meta_path=meta_path,
                two_stems=preset.two_stems,
                prefer_dml=prefer_dml,
                cancel_event=self._cancel_event,
                on_progress=_emit,
            )
        except InterruptedError as exc:
            raise SeparationCancelledError(str(exc)) from exc
        except Exception:
            if not prefer_dml:
                raise
            if on_progress:
                on_progress(
                    SeparationProgress(
                        5.0,
                        time.monotonic() - start,
                        None,
                        "DirectML GPU unavailable for this model; retrying on CPU...",
                    )
                )
            try:
                stems, active_provider = separate_audio_onnx(
                    input_wav=input_path,
                    output_dir=stem_dir,
                    onnx_path=onnx_path,
                    meta_path=meta_path,
                    two_stems=preset.two_stems,
                    prefer_dml=False,
                    cancel_event=self._cancel_event,
                    on_progress=_emit,
                )
            except InterruptedError as exc:
                raise SeparationCancelledError(str(exc)) from exc

        used_device = (
            ComputeDevice(
                device="directml",
                name="DirectML (DX12)",
                backend="DirectML",
                recommended_segment=self.device.recommended_segment,
            )
            if active_provider == "DmlExecutionProvider"
            else ComputeDevice(
                device="cpu",
                name=f"{os.cpu_count() or 1} threads",
                backend="CPU",
                recommended_segment=7,
            )
        )
        elapsed = time.monotonic() - start
        if on_progress:
            on_progress(
                SeparationProgress(
                    percent=100.0,
                    elapsed_seconds=elapsed,
                    eta_seconds=0.0,
                    message="Separation complete.",
                )
            )
        return SeparationResult(
            preset_key=preset.key,
            model_name=preset.model_name,
            device=used_device,
            output_dir=stem_dir,
            stems=stems,
            elapsed_seconds=elapsed,
        )

    def separate(
        self,
        input_wav: Path,
        output_dir: Optional[Path] = None,
        preset_key: str = DEFAULT_PRESET_KEY,
        on_progress: Optional[ProgressCallback] = None,
        use_onnx: Optional[bool] = None,
    ) -> SeparationResult:
        """Separate an already-ingested WAV file into stems.

        Prefers the universal ONNX Runtime (DirectML GPU -> CPU) backend when an
        exported `.onnx` model is present (unless `use_onnx=False`), falling back
        seamlessly to the PyTorch Demucs subprocess.
        """
        self.reset_cancel()
        self.config.ensure_directories()

        input_path = Path(input_wav).resolve()
        if not input_path.exists():
            raise SeparationError(f"Input audio file not found: {input_path}")

        preset = get_preset(preset_key)
        target_root = (output_dir or (self.config.library_dir / input_path.stem)).resolve()
        target_root.mkdir(parents=True, exist_ok=True)

        # Universal ONNX + DirectML path (works on NVIDIA, AMD, Intel GPUs + CPU)
        if use_onnx is not False and is_onnxruntime_available():
            onnx_pair = find_onnx_model(
                preset.model_name,
                self.config.models_dir,
                bundled_models_dir=self.config.bundled_models_dir,
            )
            if onnx_pair is not None:
                return self._separate_onnx(
                    input_path=input_path,
                    target_root=target_root,
                    preset=preset,
                    onnx_path=onnx_pair[0],
                    meta_path=onnx_pair[1],
                    on_progress=on_progress,
                )
            if use_onnx is True:
                raise SeparationError(
                    f"ONNX model '{preset.model_name}.onnx' not found in {self.config.models_dir / 'onnx'}."
                )

        env = os.environ.copy()
        env.setdefault("TORCH_HOME", str(self.config.models_dir))
        env.setdefault("HF_HUB_CACHE", str(self.config.models_dir))
        env["PYTHONIOENCODING"] = "utf-8"

        # Demucs CLI only supports cuda/mps/cpu (DirectML is handled by ONNX above)
        demucs_device = self.device
        if demucs_device.device == "directml":
            demucs_device = ComputeDevice(
                device="cpu",
                name=f"{os.cpu_count() or 1} threads",
                backend="CPU",
                recommended_segment=7,
            )

        cmd = build_demucs_command(input_path, target_root, preset, demucs_device)
        start = time.monotonic()

        if on_progress:
            on_progress(
                SeparationProgress(
                    percent=0.0,
                    elapsed_seconds=0.0,
                    eta_seconds=None,
                    message=f"Starting {preset.label} on {self.device.badge_label}...",
                )
            )

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except FileNotFoundError as exc:
            raise SeparationError("Failed to launch Python for Demucs separation.") from exc

        output_lines: deque[str] = deque(maxlen=200)
        line_count = 0
        last_emit_time = 0.0
        last_emit_pct = -1
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if self._cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                    raise SeparationCancelledError("Stem separation was cancelled.")
                line = raw_line.strip()
                if line:
                    output_lines.append(line)
                    line_count += 1
                    if on_progress:
                        match = _TQDM_PCT_RE.search(line)
                        if match:
                            pct = min(95.0, max(5.0, float(int(match.group(1))) * 0.95))
                        else:
                            pct = min(95.0, max(5.0, line_count * 2.0))
                        now = time.monotonic()
                        int_pct = int(pct)
                        if (now - last_emit_time) >= 0.15 or int_pct > last_emit_pct:
                            last_emit_time = now
                            last_emit_pct = int_pct
                            on_progress(
                                SeparationProgress(
                                    percent=pct,
                                    elapsed_seconds=now - start,
                                    eta_seconds=None,
                                    message=line,
                                )
                            )

            return_code = proc.wait()
            if self._cancel_event.is_set():
                raise SeparationCancelledError("Stem separation was cancelled.")
            if return_code != 0:
                tail = "\n".join(list(output_lines)[-10:])
                if "No module named demucs" in tail:
                    raise SeparationError(
                        "Demucs is not installed. Install AI dependencies with: "
                        "pip install torch torchaudio demucs"
                    )
                raise SeparationError(f"Demucs failed (exit {return_code}):\n{tail}")
        finally:
            clear_device_cache(self.device.device)

        stem_dir = target_root / preset.model_name / input_path.stem
        stems: dict[str, Path] = {}
        for stem_name in preset.stems:
            candidate = stem_dir / f"{stem_name}.wav"
            if candidate.exists():
                stems[stem_name] = candidate

        if not stems:
            raise SeparationError(f"No output stems found in {stem_dir}.")

        elapsed = time.monotonic() - start
        if on_progress:
            on_progress(
                SeparationProgress(
                    percent=100.0,
                    elapsed_seconds=elapsed,
                    eta_seconds=0.0,
                    message="Separation complete.",
                )
            )

        return SeparationResult(
            preset_key=preset.key,
            model_name=preset.model_name,
            device=demucs_device,
            output_dir=stem_dir,
            stems=stems,
            elapsed_seconds=elapsed,
        )
