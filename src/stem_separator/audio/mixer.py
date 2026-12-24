"""Sample-accurate multi-track mixer and playback engine (SRS FR-3.1, FR-3.5)."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class StemTrackState:
    """Per-stem mixer controls (volume 0%-150%, mute, solo, pan -1..+1)."""

    volume: float = 1.0
    muted: bool = False
    solo: bool = False
    pan: float = 0.0  # -1.0 (L) to +1.0 (R)


class MultiTrackMixer:
    """Lock-safe, sample-accurate mixer keeping all stems aligned to one clock."""

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.RLock()
        self._stems: dict[str, np.ndarray] = {}
        self._states: dict[str, StemTrackState] = {}
        self._num_frames: int = 0

    @property
    def num_frames(self) -> int:
        with self._lock:
            return self._num_frames

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            return self._num_frames / self.sample_rate if self.sample_rate > 0 else 0.0

    @property
    def stem_names(self) -> list[str]:
        with self._lock:
            return list(self._stems.keys())

    def load_stem(self, name: str, audio: np.ndarray) -> None:
        """Load a stem array shaped (frames, 2) or (frames,) as float32 stereo."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.repeat(arr[:, np.newaxis], 2, axis=1)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]

        with self._lock:
            self._stems[name] = arr
            self._states.setdefault(name, StemTrackState())
            self._num_frames = max(self._num_frames, arr.shape[0])

    def load_stem_file(self, name: str, path: str | Path) -> None:
        """Load a stem audio file (WAV/FLAC/OGG) from disk using soundfile."""
        import soundfile as sf  # type: ignore[import-untyped]

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if sr != self.sample_rate:
            raise ValueError(
                f"Sample rate mismatch for stem '{name}': expected {self.sample_rate}, got {sr}."
            )
        self.load_stem(name, data)

    def clear(self) -> None:
        with self._lock:
            self._stems.clear()
            self._states.clear()
            self._num_frames = 0

    def get_state(self, name: str) -> StemTrackState:
        with self._lock:
            state = self._states[name]
            return StemTrackState(
                volume=state.volume,
                muted=state.muted,
                solo=state.solo,
                pan=state.pan,
            )

    def set_volume(self, name: str, volume: float) -> None:
        with self._lock:
            self._states[name].volume = max(0.0, min(1.5, float(volume)))

    def set_mute(self, name: str, muted: bool) -> None:
        with self._lock:
            self._states[name].muted = bool(muted)

    def set_solo(self, name: str, solo: bool) -> None:
        with self._lock:
            self._states[name].solo = bool(solo)

    def set_pan(self, name: str, pan: float) -> None:
        with self._lock:
            self._states[name].pan = max(-1.0, min(1.0, float(pan)))

    @staticmethod
    def _pan_gains(pan: float) -> tuple[float, float]:
        """Linear-center-unity stereo pan gains (-1.0 L, 0.0 C, +1.0 R)."""
        if pan == 0.0:
            return 1.0, 1.0
        # Equal-power feel scaled so center (0.0) is exactly (1.0, 1.0)
        left = min(1.0, 1.0 - pan) if pan > 0 else 1.0
        right = min(1.0, 1.0 + pan) if pan < 0 else 1.0
        return left, right

    def mix_block(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Return a float32 stereo block (num_frames, 2) summed at the exact sample offset."""
        out = np.zeros((num_frames, 2), dtype=np.float32)
        if num_frames <= 0:
            return out

        with self._lock:
            if not self._stems:
                return out

            any_solo = any(state.solo for state in self._states.values())
            for name, data in self._stems.items():
                state = self._states[name]
                if any_solo:
                    if not state.solo:
                        continue
                elif state.muted:
                    continue

                if state.volume <= 0.0:
                    continue

                end_frame = start_frame + num_frames
                if start_frame >= data.shape[0] or end_frame <= 0:
                    continue

                src_start = max(0, start_frame)
                src_end = min(data.shape[0], end_frame)
                dst_start = src_start - start_frame
                dst_end = dst_start + (src_end - src_start)

                left_gain, right_gain = self._pan_gains(state.pan)
                chunk = data[src_start:src_end]
                out[dst_start:dst_end, 0] += chunk[:, 0] * (state.volume * left_gain)
                out[dst_start:dst_end, 1] += chunk[:, 1] * (state.volume * right_gain)

        return out

    def mix_full(self, clip: bool = True) -> np.ndarray:
        """Render the complete mixed track as float32 stereo (frames, 2)."""
        total = self.num_frames
        mixed = self.mix_block(0, total)
        if clip:
            np.clip(mixed, -1.0, 1.0, out=mixed)
        return mixed


class AudioPlayer:
    """Real-time multi-track playback controller backed by sounddevice."""

    def __init__(self, mixer: MultiTrackMixer, block_size: int = 1024) -> None:
        self.mixer = mixer
        self.block_size = block_size
        self._frame_pos: int = 0
        self._playing: bool = False
        self._stream: Optional[object] = None
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return self._frame_pos / self.mixer.sample_rate if self.mixer.sample_rate > 0 else 0.0

    def seek(self, seconds: float) -> None:
        with self._lock:
            target = int(round(max(0.0, seconds) * self.mixer.sample_rate))
            self._frame_pos = min(target, self.mixer.num_frames)

    def _callback(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        with self._lock:
            if not self._playing:
                outdata.fill(0.0)
                return
            pos = self._frame_pos
            self._frame_pos += frames
            if self._frame_pos >= self.mixer.num_frames:
                self._frame_pos = self.mixer.num_frames
                self._playing = False

        block = self.mixer.mix_block(pos, frames)
        np.clip(block, -1.0, 1.0, out=outdata)

    def play(self) -> None:
        import sounddevice as sd  # type: ignore[import-untyped]

        with self._lock:
            if self._frame_pos >= self.mixer.num_frames:
                self._frame_pos = 0
            self._playing = True
            if self._stream is None:
                self._stream = sd.OutputStream(
                    samplerate=self.mixer.sample_rate,
                    channels=2,
                    dtype="float32",
                    blocksize=self.block_size,
                    callback=self._callback,
                )
                self._stream.start()  # type: ignore[attr-defined]

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._frame_pos = 0
            stream = self._stream
            self._stream = None
        if stream is not None:
            stream.stop()  # type: ignore[attr-defined]
            stream.close()  # type: ignore[attr-defined]
