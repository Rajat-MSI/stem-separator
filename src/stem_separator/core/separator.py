"""Offline AI stem separation engine wrapping Demucs (SRS FR-2.1 to FR-2.4)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from stem_separator.config import AppConfig
from stem_separator.core.hardware import ComputeDevice, clear_device_cache, detect_compute_device
from stem_separator.models.presets import DEFAULT_PRESET_KEY, SeparationPreset, get_preset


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

    def separate(
        self,
        input_wav: Path,
        output_dir: Optional[Path] = None,
        preset_key: str = DEFAULT_PRESET_KEY,
        on_progress: Optional[ProgressCallback] = None,
    ) -> SeparationResult:
        """Separate an already-ingested WAV file into stems.

        Uses a subprocess running `python -m demucs.separate` so cancellation
        immediately terminates inference and keeps the UI responsive.
        """
        self.reset_cancel()
        self.config.ensure_directories()

        input_path = Path(input_wav).resolve()
        if not input_path.exists():
            raise SeparationError(f"Input audio file not found: {input_path}")

        preset = get_preset(preset_key)
        target_root = (output_dir or (self.config.library_dir / input_path.stem)).resolve()
        target_root.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.setdefault("TORCH_HOME", str(self.config.models_dir))
        env.setdefault("HF_HUB_CACHE", str(self.config.models_dir))
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = build_demucs_command(input_path, target_root, preset, self.device)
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

        output_lines: list[str] = []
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
                    if on_progress:
                        elapsed = time.monotonic() - start
                        on_progress(
                            SeparationProgress(
                                percent=min(95.0, max(5.0, len(output_lines) * 2.0)),
                                elapsed_seconds=elapsed,
                                eta_seconds=None,
                                message=line,
                            )
                        )

            return_code = proc.wait()
            if self._cancel_event.is_set():
                raise SeparationCancelledError("Stem separation was cancelled.")
            if return_code != 0:
                tail = "\n".join(output_lines[-10:])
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
            device=self.device,
            output_dir=stem_dir,
            stems=stems,
            elapsed_seconds=elapsed,
        )
