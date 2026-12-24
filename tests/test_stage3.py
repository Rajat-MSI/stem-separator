"""Unit tests for Stage 3 sample-accurate multi-track mixer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from stem_separator.audio.mixer import MultiTrackMixer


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
