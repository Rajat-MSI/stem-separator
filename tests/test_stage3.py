"""Unit tests for Stage 3 sample-accurate multi-track mixer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from stem_separator.audio.mixer import AudioPlayer, MultiTrackMixer


def test_default_mix_reproduces_sum_exactly() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    a = np.full((100, 2), 0.25, dtype=np.float32)
    b = np.full((100, 2), 0.15, dtype=np.float32)
    mixer.load_stem("vocals", a)
    mixer.load_stem("drums", b)

    mixed = mixer.mix_block(0, 100)
    assert mixed.shape == (100, 2)
    assert np.allclose(mixed, 0.40, atol=1e-6)


def test_volume_clamping_and_gain() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("bass", np.ones((10, 2), dtype=np.float32) * 0.5)
    mixer.set_volume("bass", 2.0)  # Clamped to 1.5
    assert mixer.get_state("bass").volume == 1.5
    mixed = mixer.mix_block(0, 10)
    assert np.allclose(mixed, 0.75, atol=1e-6)

    mixer.set_volume("bass", -1.0)  # Clamped to 0.0
    assert mixer.get_state("bass").volume == 0.0
    assert np.allclose(mixer.mix_block(0, 10), 0.0)


def test_mute_and_solo_precedence() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("vocals", np.full((16, 2), 0.2, dtype=np.float32))
    mixer.load_stem("drums", np.full((16, 2), 0.5, dtype=np.float32))

    mixer.set_mute("drums", True)
    assert np.allclose(mixer.mix_block(0, 16), 0.2, atol=1e-6)

    # Solo overrides mute on the soloed track and silences non-soloed tracks
    mixer.set_solo("drums", True)
    assert np.allclose(mixer.mix_block(0, 16), 0.5, atol=1e-6)


def test_stereo_panning() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("other", np.ones((10, 2), dtype=np.float32))

    mixer.set_pan("other", -1.0)  # Full left
    left_mix = mixer.mix_block(0, 10)
    assert np.allclose(left_mix[:, 0], 1.0)
    assert np.allclose(left_mix[:, 1], 0.0)

    mixer.set_pan("other", 1.0)  # Full right
    right_mix = mixer.mix_block(0, 10)
    assert np.allclose(right_mix[:, 0], 0.0)
    assert np.allclose(right_mix[:, 1], 1.0)


def test_mix_block_pads_past_end() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("vocals", np.ones((50, 2), dtype=np.float32))
    block = mixer.mix_block(40, 20)
    assert block.shape == (20, 2)
    assert np.allclose(block[:10], 1.0)
    assert np.allclose(block[10:], 0.0)


def test_load_stem_file_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "stem.wav"
    data = np.full((441, 2), 0.3, dtype=np.float32)
    sf.write(str(wav_path), data, 44100, subtype="FLOAT")

    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem_file("vocals", wav_path)
    assert mixer.num_frames == 441
    assert np.allclose(mixer.mix_full(), 0.3, atol=1e-5)


def test_audio_player_bypass_is_bit_exact() -> None:
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("vocals", sine)
    player = AudioPlayer(mixer)
    chunk, overlap_tail = player._process_chunk(0, 10000, rate=1.0, semitones=0)
    assert overlap_tail is None
    assert chunk.shape == (10000, 2)
    assert np.allclose(chunk, sine[:10000], atol=1e-6)


def test_audio_player_bypass_stream_has_zero_seam_pop() -> None:
    import time

    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sine = np.stack([0.5 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("sine", sine)
    player = AudioPlayer(mixer, block_size=2048)

    with player._cond:
        player._playing = True
        player._ensure_dsp_thread()
        player._cond.notify_all()

    try:
        collected: list[np.ndarray] = []
        # Stream > 1.0s so at least 2 chunk boundaries (at 0.45s and 0.90s) are crossed
        for _ in range(25):
            time.sleep(0.025)
            out = np.zeros((2048, 2), dtype=np.float32)
            player._callback(out, 2048, None, None)
            collected.append(out)
        streamed = np.concatenate(collected, axis=0)
        assert np.allclose(streamed, sine[: streamed.shape[0]], atol=1e-6)
    finally:
        player.stop()


def test_audio_player_live_tempo_and_pitch_streaming() -> None:
    import time

    sr = 44100
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    sine = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("vocals", sine)
    player = AudioPlayer(mixer, block_size=2048)

    # Start DSP thread without opening hardware audio device
    with player._cond:
        player._playing = True
        player._ensure_dsp_thread()
        player._cond.notify_all()

    try:
        # Wait for initial bypass buffer
        time.sleep(0.15)
        out = np.zeros((2048, 2), dtype=np.float32)
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) > 0.1

        # Change tempo and key mid-stream — must keep producing non-zero audio
        player.tempo_rate = 1.5
        player.pitch_semitones = 4
        time.sleep(0.35)
        for _ in range(5):
            player._callback(out, 2048, None, None)
            assert float(np.max(np.abs(out))) > 0.05
            assert np.isfinite(out).all()
        assert player.position_seconds > 0.1

        # Measure dominant frequency of a stretched+pitched chunk directly
        shifted, overlap_tail = player._process_chunk(sr, int(sr * 0.5), rate=1.5, semitones=4)
        assert overlap_tail is not None and overlap_tail.shape[0] > 1
        assert abs(shifted.shape[0] - int(round(sr * 0.5 / 1.5))) <= 128
        fft = np.abs(np.fft.rfft(shifted[:, 0]))
        freq = float(np.fft.rfftfreq(len(shifted[:, 0]), 1.0 / sr)[int(np.argmax(fft))])
        expected_freq = 440.0 * (2.0 ** (4.0 / 12.0))
        assert abs(freq - expected_freq) < 8.0

        # Seek mid-stream and confirm continuous audio resumes from target position
        player.seek(2.0)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and player._queued_frames == 0:
            time.sleep(0.02)
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) > 0.05
        assert 1.9 <= player.position_seconds <= 2.4
    finally:
        player.stop()


def test_audio_player_eof_drains_cleanly() -> None:
    import time

    sr = 44100
    short = np.full((6000, 2), 0.2, dtype=np.float32)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("vocals", short)
    player = AudioPlayer(mixer, block_size=2048)

    with player._cond:
        player._playing = True
        player._ensure_dsp_thread()
        player._cond.notify_all()

    try:
        time.sleep(0.15)
        out = np.zeros((2048, 2), dtype=np.float32)
        for _ in range(6):
            player._callback(out, 2048, None, None)
        assert player.is_playing is False
        assert abs(player.position_seconds - (6000 / sr)) < 1e-4
    finally:
        player.stop()
