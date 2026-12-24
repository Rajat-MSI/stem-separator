"""Sample-accurate multi-track mixer and playback engine (SRS FR-3.1, FR-3.5)."""

from __future__ import annotations

import math
import threading
from collections import deque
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


@dataclass
class _AudioChunk:
    """Processed stereo audio block mapped to its source frame range."""

    audio: np.ndarray  # shape (frames, 2), float32
    src_start: float
    src_end: float
    offset: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.audio.shape[0] - self.offset)


def _crossfade_in(new_audio: np.ndarray, prev_tail: np.ndarray) -> np.ndarray:
    """Blend `prev_tail` smoothly into the beginning of `new_audio`."""
    fade_len = min(new_audio.shape[0], prev_tail.shape[0])
    if fade_len <= 1:
        return new_audio
    out = new_audio.copy()
    alpha = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, np.newaxis]
    out[:fade_len] = prev_tail[-fade_len:] * (1.0 - alpha) + out[:fade_len] * alpha
    return out


class AudioPlayer:
    """Real-time multi-track playback engine with producer-consumer streaming DSP.

    Runs `pedalboard.time_stretch` (Rubber Band C++ engine with phase continuity
    and formant preservation) on a dedicated background worker thread so the
    PortAudio callback never blocks, drops out, or produces silence.
    """

    OUT_CHUNK_SECONDS = 0.45
    TARGET_BUFFER_SECONDS = 0.90
    CONTEXT_PAD_SECONDS = 0.06
    CROSSFADE_SECONDS = 0.02

    def __init__(self, mixer: MultiTrackMixer, block_size: int = 2048) -> None:
        self.mixer = mixer
        self.block_size = block_size
        self._frame_pos: float = 0.0
        self._playing: bool = False
        self._tempo_rate: float = 1.0
        self._pitch_semitones: int = 0
        self._generation: int = 0
        self._reanchor_pending: bool = False
        self._eof_queued: bool = False
        self._stream: Optional[object] = None
        self._dsp_thread: Optional[threading.Thread] = None
        self._dsp_stop = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[_AudioChunk] = deque()
        self._queued_frames: int = 0
        self._last_tail: Optional[np.ndarray] = None

    @property
    def tempo_rate(self) -> float:
        with self._lock:
            return self._tempo_rate

    @tempo_rate.setter
    def tempo_rate(self, rate: float) -> None:
        clamped = max(0.5, min(2.0, float(rate)))
        with self._cond:
            if abs(clamped - self._tempo_rate) < 1e-4:
                return
            self._tempo_rate = clamped
            self._generation += 1
            self._reanchor_pending = True
            self._eof_queued = False
            self._cond.notify_all()

    @property
    def pitch_semitones(self) -> int:
        with self._lock:
            return self._pitch_semitones

    @pitch_semitones.setter
    def pitch_semitones(self, semitones: int) -> None:
        clamped = max(-12, min(12, int(semitones)))
        with self._cond:
            if clamped == self._pitch_semitones:
                return
            self._pitch_semitones = clamped
            self._generation += 1
            self._reanchor_pending = True
            self._eof_queued = False
            self._cond.notify_all()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return self._frame_pos / self.mixer.sample_rate if self.mixer.sample_rate > 0 else 0.0

    def seek(self, seconds: float) -> None:
        with self._cond:
            target = float(max(0.0, seconds) * self.mixer.sample_rate)
            self._frame_pos = min(target, float(self.mixer.num_frames))
            self._generation += 1
            self._reanchor_pending = False
            self._eof_queued = False
            self._queue.clear()
            self._queued_frames = 0
            self._last_tail = None
            self._cond.notify_all()

    def _process_chunk(
        self,
        src_start: int,
        src_len: int,
        rate: float,
        semitones: int,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Mix and (if needed) time-stretch/pitch-shift a single stereo chunk.

        Returns `(audio, overlap_tail)` where `overlap_tail` is the time-aligned
        post-`src_end` slice (in active DSP mode) for click-free blending into
        the start of the next consecutive chunk, or `None` in bypass mode.
        """
        sr = self.mixer.sample_rate
        total_frames = self.mixer.num_frames
        src_end = min(total_frames, src_start + src_len)
        actual_len = src_end - src_start
        if actual_len <= 0:
            return np.zeros((0, 2), dtype=np.float32), None

        # Fast bypass: exact contiguous mix, zero DSP and zero crossfade needed
        if abs(rate - 1.0) < 1e-4 and semitones == 0:
            return self.mixer.mix_block(src_start, actual_len), None

        # Pad source context on both sides so time_stretch seams stay clean
        pad_frames = int(round(self.CONTEXT_PAD_SECONDS * sr))
        xf_out_frames = int(round(self.CROSSFADE_SECONDS * sr))
        padded_start = max(0, src_start - pad_frames)
        left_pad = src_start - padded_start
        padded_end = min(total_frames, src_end + pad_frames)
        right_pad = padded_end - src_end

        mixed = self.mixer.mix_block(padded_start, padded_end - padded_start)
        if mixed.shape[0] < 2048:
            return self.mixer.mix_block(src_start, actual_len), None

        try:
            from pedalboard import time_stretch  # type: ignore[import-untyped]

            stretched = time_stretch(
                np.ascontiguousarray(mixed.T, dtype=np.float32),
                sr,
                stretch_factor=float(rate),
                pitch_shift_in_semitones=float(semitones),
                high_quality=True,
                preserve_formants=True,
            )
            out = np.ascontiguousarray(stretched.T, dtype=np.float32)
        except Exception:
            return self.mixer.mix_block(src_start, actual_len), None

        trim_left = int(round(left_pad / rate))
        trim_right = int(round(right_pad / rate))
        expected_out = max(1, int(round(actual_len / rate)))
        if trim_left >= out.shape[0]:
            trim_left = 0
        end_idx = out.shape[0] - trim_right if trim_right > 0 else out.shape[0]
        if end_idx <= trim_left:
            end_idx = min(out.shape[0], trim_left + expected_out)
        trimmed = out[trim_left:end_idx]

        if trimmed.shape[0] == 0:
            return self.mixer.mix_block(src_start, actual_len), None

        # Extract time-aligned post-end overlap slice [src_end, src_end + CROSSFADE_SECONDS]
        # so blending into the next chunk NEVER jumps backward in time.
        overlap_tail: Optional[np.ndarray] = None
        if src_end < total_frames and end_idx < out.shape[0]:
            tail_end = min(out.shape[0], end_idx + xf_out_frames)
            if tail_end - end_idx > 1:
                overlap_tail = out[end_idx:tail_end].copy()

        return trimmed, overlap_tail

    def _dsp_loop(self) -> None:
        """Background producer filling the playback queue ahead of the audio callback."""
        sr = self.mixer.sample_rate
        out_chunk_frames = max(self.block_size * 2, int(round(self.OUT_CHUNK_SECONDS * sr)))
        target_buffer_frames = max(out_chunk_frames * 2, int(round(self.TARGET_BUFFER_SECONDS * sr)))

        worker_gen = -1
        worker_src_pos = 0
        prev_overlap_tail: Optional[np.ndarray] = None

        while not self._dsp_stop.is_set():
            with self._cond:
                while (
                    not self._dsp_stop.is_set()
                    and (
                        not self._playing
                        or (
                            not self._reanchor_pending
                            and worker_gen == self._generation
                            and (self._eof_queued or self._queued_frames >= target_buffer_frames)
                        )
                    )
                ):
                    self._cond.wait(timeout=0.05)

                if self._dsp_stop.is_set():
                    break

                cur_gen = self._generation
                rate = self._tempo_rate
                semi = self._pitch_semitones
                reanchor = self._reanchor_pending or (worker_gen != cur_gen)

                if reanchor:
                    worker_gen = cur_gen
                    worker_src_pos = int(round(self._frame_pos))
                    # Anchor slightly ahead only when replacing an active queue mid-play
                    if self._reanchor_pending and self._queue:
                        head = self._queue[0]
                        if head.remaining > 0:
                            lookahead = min(int(round(0.20 * sr)), self._queued_frames)
                            est_src = head.src_start + (
                                (head.offset + lookahead)
                                / max(1, head.audio.shape[0])
                                * (head.src_end - head.src_start)
                            )
                            worker_src_pos = min(
                                self.mixer.num_frames,
                                max(int(round(self._frame_pos)), int(round(est_src))),
                            )
                    prev_overlap_tail = None
                    was_reanchor = self._reanchor_pending
                else:
                    was_reanchor = False

                total_frames = self.mixer.num_frames
                if worker_src_pos >= total_frames:
                    self._eof_queued = True
                    self._reanchor_pending = False
                    continue

                src_len = max(1, int(round(out_chunk_frames * rate)))
                src_start = worker_src_pos
                src_end = min(total_frames, src_start + src_len)

            # Heavy DSP runs completely outside the lock & PortAudio callback
            audio, next_overlap_tail = self._process_chunk(src_start, src_end - src_start, rate, semi)
            if audio.shape[0] == 0:
                with self._cond:
                    if cur_gen == self._generation:
                        self._eof_queued = True
                        self._reanchor_pending = False
                continue

            with self._cond:
                # Discard result if user changed tempo/pitch/seek while we computed
                if cur_gen != self._generation or self._dsp_stop.is_set():
                    continue

                if was_reanchor:
                    # Seamless crossfade from whatever just played into the new tempo/pitch
                    if self._last_tail is not None and self._last_tail.shape[0] > 1:
                        audio = _crossfade_in(audio, self._last_tail)
                    self._queue.clear()
                    self._queued_frames = 0
                    self._reanchor_pending = False
                elif prev_overlap_tail is not None and prev_overlap_tail.shape[0] > 1:
                    # Time-aligned crossfade only in active DSP mode (None in 1.0x/0st bypass)
                    audio = _crossfade_in(audio, prev_overlap_tail)

                prev_overlap_tail = next_overlap_tail

                self._queue.append(
                    _AudioChunk(
                        audio=audio,
                        src_start=float(src_start),
                        src_end=float(src_end),
                    )
                )
                self._queued_frames += audio.shape[0]
                worker_src_pos = src_end
                if worker_src_pos >= self.mixer.num_frames:
                    self._eof_queued = True

    def _callback(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        """Lightweight PortAudio callback: drains pre-computed chunks with zero DSP."""
        outdata.fill(0.0)
        written = 0
        crossfade_frames = int(round(self.CROSSFADE_SECONDS * self.mixer.sample_rate))

        with self._cond:
            if not self._playing:
                return

            while written < frames and self._queue:
                chunk = self._queue[0]
                take = min(frames - written, chunk.remaining)
                if take > 0:
                    start = chunk.offset
                    end = start + take
                    outdata[written : written + take] = chunk.audio[start:end]
                    chunk.offset = end
                    self._queued_frames -= take
                    written += take

                    chunk_len = max(1, chunk.audio.shape[0])
                    frac = chunk.offset / chunk_len
                    self._frame_pos = chunk.src_start + frac * (chunk.src_end - chunk.src_start)

                if chunk.remaining <= 0:
                    self._queue.popleft()

            if written > 0:
                np.clip(outdata, -1.0, 1.0, out=outdata)
                if written >= crossfade_frames:
                    self._last_tail = outdata[written - crossfade_frames : written].copy()
                else:
                    self._last_tail = outdata[:written].copy()

            if self._eof_queued and not self._queue:
                self._frame_pos = float(self.mixer.num_frames)
                self._playing = False

            self._cond.notify_all()

    def _ensure_dsp_thread(self) -> None:
        if self._dsp_thread is None or not self._dsp_thread.is_alive():
            self._dsp_stop.clear()
            self._dsp_thread = threading.Thread(target=self._dsp_loop, daemon=True)
            self._dsp_thread.start()

    def play(self) -> None:
        import sounddevice as sd  # type: ignore[import-untyped]

        with self._cond:
            if self._frame_pos >= self.mixer.num_frames:
                self._frame_pos = 0.0
                self._queue.clear()
                self._queued_frames = 0
                self._last_tail = None
            self._eof_queued = False
            self._playing = True
            self._ensure_dsp_thread()
            self._cond.notify_all()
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
        with self._cond:
            self._playing = False
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._playing = False
            self._frame_pos = 0.0
            self._generation += 1
            self._reanchor_pending = False
            self._eof_queued = False
            self._queue.clear()
            self._queued_frames = 0
            self._last_tail = None
            self._dsp_stop.set()
            stream = self._stream
            self._stream = None
            dsp_thread = self._dsp_thread
            self._dsp_thread = None
            self._cond.notify_all()
        if stream is not None:
            stream.stop()  # type: ignore[attr-defined]
            stream.close()  # type: ignore[attr-defined]
        if dsp_thread is not None and dsp_thread.is_alive():
            dsp_thread.join(timeout=1.5)
