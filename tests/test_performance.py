"""Regression & performance verification tests for the optimization pass."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stem_separator.audio.exporter import export_mixer_streaming
from stem_separator.audio.ingestion import _ensure_stereo_and_resample
from stem_separator.audio.mixer import AudioPlayer, MultiTrackMixer
from stem_separator.config import AppConfig
from stem_separator.core.extras import analyze_track_features
from stem_separator.core.hardware import ComputeDevice
from stem_separator.core.separator import StemSeparator
from stem_separator.storage.library import ProjectLibrary


def test_mix_block_into_matches_mix_block_and_reuses_buffer() -> None:
    mixer = MultiTrackMixer(sample_rate=44100)
    mixer.load_stem("vocals", np.full((1000, 2), 0.25, dtype=np.float32))
    mixer.load_stem("drums", np.full((1000, 2), 0.10, dtype=np.float32))
    mixer.set_pan("drums", -0.5)

    buf = np.empty((256, 2), dtype=np.float32)
    res = mixer.mix_block_into(100, 256, buf)
    expected = mixer.mix_block(100, 256)
    assert res.base is buf or np.shares_memory(res, buf)
    assert np.allclose(res, expected, atol=1e-7)


def test_bypass_mixer_controls_take_effect_on_next_callback() -> None:
    sr = 44100
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("vocals", np.full((sr * 2, 2), 0.5, dtype=np.float32))
    mixer.load_stem("drums", np.full((sr * 2, 2), 0.2, dtype=np.float32))
    player = AudioPlayer(mixer, block_size=2048)

    with player._cond:
        player._playing = True
        player._ensure_dsp_thread()
        player._cond.notify_all()

    try:
        out = np.zeros((2048, 2), dtype=np.float32)
        player._callback(out, 2048, None, None)
        assert np.allclose(out, 0.7, atol=1e-5)

        # Mute vocals — MUST reflect on the very next callback block (0ms queue lag)
        mixer.set_mute("vocals", True)
        player._callback(out, 2048, None, None)
        assert np.allclose(out, 0.2, atol=1e-5)

        # Volume change — immediate on next block
        mixer.set_volume("drums", 0.5)
        player._callback(out, 2048, None, None)
        assert np.allclose(out, 0.1, atol=1e-5)

        # Pan hard left — immediate on next block
        mixer.set_pan("drums", -1.0)
        player._callback(out, 2048, None, None)
        assert np.allclose(out[:, 0], 0.1, atol=1e-5)
        assert np.allclose(out[:, 1], 0.0, atol=1e-5)

        # Solo overrides mute — immediate on next block
        mixer.set_solo("vocals", True)
        player._callback(out, 2048, None, None)
        assert np.allclose(out, 0.5, atol=1e-5)
    finally:
        player.stop()


def test_bypass_to_dsp_to_bypass_has_no_silence_gap() -> None:
    sr = 44100
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    sine = np.stack([0.4 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("tone", sine)
    player = AudioPlayer(mixer, block_size=2048)

    with player._cond:
        player._playing = True
        player._ensure_dsp_thread()
        player._cond.notify_all()

    try:
        out = np.zeros((2048, 2), dtype=np.float32)
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) > 0.2

        # Trigger DSP transition and call callback IMMEDIATELY (before DSP finishes)
        player.pitch_semitones = 3
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) > 0.1  # live bypass bridge prevents silence gap

        # Wait for DSP chunk and confirm continuous shifted audio
        time.sleep(0.35)
        for _ in range(4):
            player._callback(out, 2048, None, None)
            assert float(np.max(np.abs(out))) > 0.05
            assert np.isfinite(out).all()

        # Return to bypass — confirm immediate continuous audio + instant control again
        player.pitch_semitones = 0
        time.sleep(0.15)
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) > 0.1
        mixer.set_volume("tone", 0.0)
        player._callback(out, 2048, None, None)
        player._callback(out, 2048, None, None)
        assert float(np.max(np.abs(out))) < 1e-5
    finally:
        player.stop()


def test_analyze_track_features_runs_single_librosa_pass(tmp_path: Path) -> None:
    sr = 22050
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    # A minor triad-like harmonic signal
    sig = 0.2 * (
        np.sin(2 * np.pi * 220 * t)
        + np.sin(2 * np.pi * 261.63 * t)
        + np.sin(2 * np.pi * 329.63 * t)
    )
    wav_path = tmp_path / "am.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    import librosa  # type: ignore[import-untyped]

    with (
        patch.object(librosa, "load", wraps=librosa.load) as load_spy,
        patch.object(librosa.effects, "harmonic", wraps=librosa.effects.harmonic) as harm_spy,
        patch.object(librosa.feature, "chroma_cqt", wraps=librosa.feature.chroma_cqt) as cqt_spy,
        patch.object(librosa.beat, "beat_track", wraps=librosa.beat.beat_track) as beat_spy,
    ):
        bpm, key, chords = analyze_track_features(wav_path)

    assert load_spy.call_count == 1
    assert harm_spy.call_count == 1
    assert cqt_spy.call_count == 1
    assert beat_spy.call_count == 1
    assert bpm >= 0.0
    assert key is not None and "A" in key
    assert len(chords) >= 1


def test_export_mixer_streaming_bypass_and_dsp(tmp_path: Path) -> None:
    sr = 44100
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    sine = np.stack([0.35 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    mixer = MultiTrackMixer(sample_rate=sr)
    mixer.load_stem("tone", sine)

    bypass_out = export_mixer_streaming(mixer, tmp_path / "bypass.wav", fmt="wav24", rate=1.0, semitones=0)
    data_b, sr_b = sf.read(str(bypass_out), dtype="float32", always_2d=True)
    assert sr_b == sr
    assert data_b.shape == sine.shape
    assert np.allclose(data_b, sine, atol=1e-3)

    dsp_out = export_mixer_streaming(mixer, tmp_path / "dsp.wav", fmt="wav24", rate=1.25, semitones=2)
    data_d, sr_d = sf.read(str(dsp_out), dtype="float32", always_2d=True)
    assert sr_d == sr
    assert float(np.max(np.abs(data_d))) > 0.1
    assert np.isfinite(data_d).all()
    expected_len = int(round(len(sine) / 1.25))
    assert abs(data_d.shape[0] - expected_len) <= 256


def test_soxr_resampling_exact_length_and_stereo() -> None:
    sr_in, sr_out = 48000, 44100
    t = np.linspace(0, 0.5, sr_in // 2, endpoint=False, dtype=np.float32)
    mono = (0.5 * np.sin(2 * np.pi * 440 * t))[:, np.newaxis]
    out = _ensure_stereo_and_resample(mono, orig_sr=sr_in, target_sr=sr_out, target_channels=2)
    expected = int(round(len(mono) * (sr_out / sr_in)))
    assert out.shape == (expected, 2)
    assert out.dtype == np.float32
    assert np.allclose(out[:, 0], out[:, 1], atol=1e-6)


def test_separator_throttles_progress_and_parses_tqdm(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "sep_data")
    cfg.ensure_directories()
    wav = tmp_path / "in.wav"
    sf.write(str(wav), np.zeros((100, 2), dtype=np.float32), 44100)
    sep = StemSeparator(
        config=cfg,
        device=ComputeDevice(device="cpu", name="4 threads", backend="CPU"),
    )

    lines = [f"{i % 100}%|###| 1/10\n" for i in range(500)]
    events: list[float] = []

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            self.stdout = iter(lines)

        def wait(self, timeout=None):
            return 1

    with patch("stem_separator.core.separator.subprocess.Popen", side_effect=FakeProc):
        try:
            sep.separate(wav, output_dir=tmp_path / "out", on_progress=lambda p: events.append(p.percent))
        except Exception:
            pass

    # Throttled well below raw 500 stdout lines
    assert len(events) < 250
    assert events[0] == 0.0


def test_library_reuses_connection_and_closes_cleanly(tmp_path: Path) -> None:
    lib = ProjectLibrary(tmp_path / "lib.sqlite")
    conn_id = id(lib._conn)
    rec = lib.save_project("A", tmp_path / "a.mp3", tmp_path / "stems", "4-stem", 120.0)
    assert id(lib._conn) == conn_id
    assert len(lib.list_projects()) == 1
    assert lib.get_project(rec.id) is not None
    assert id(lib._conn) == conn_id
    lib.close()
    assert not lib._finalizer.alive


def test_ui_offscreen_smoke_preview_and_caches(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication

    from stem_separator.ui.main_window import MainWindow
    from stem_separator.ui.widgets import ExportDialog

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_dir=tmp_path / "ui_data")
    win = MainWindow(config=cfg)
    try:
        # Timer must be stopped and torch/CUDA not loaded at startup
        assert not win._timer.isActive()
        assert win.device is None

        # Background wallpaper renders once and caches pixmap
        win.resize(1240, 840)
        win.landing_bg.resize(QSize(1240, 840))
        win.landing_bg.grab()
        cached_pix = win.landing_bg._cache
        assert cached_pix is not None
        win.landing_bg.grab()
        assert win.landing_bg._cache is cached_pix

        # Preview mixer loads 6 strips with cached waveforms & ChordCloudPanel reuse
        win._load_preview_mixer("6-stem")
        assert len(win._stem_strips) == 6
        assert not win._timer.isActive()  # paused, so timer stays off

        strip = win._stem_strips[0]
        strip.waveform.resize(QSize(400, 72))
        strip.waveform.grab()
        w_cache = strip.waveform._dim_pix
        assert w_cache is not None
        strip.waveform.set_progress(0.5)
        strip.waveform.grab()
        assert strip.waveform._dim_pix is w_cache

        # HoverColorButton repaints cleanly with QPainter (no inline stylesheet)
        strip.mute_btn.setChecked(True)
        strip.mute_btn.grab()
        assert strip.mute_btn.styleSheet() == ""

        # ChordCloudPanel pools chips instead of recreating widgets
        win.chord_cloud.set_chords(["Am", "F", "C", "G"], "Am")
        pool_ref = list(win.chord_cloud._chip_pool)
        win.chord_cloud.set_chords(["Bm", "G", "D", "A"], "Bm")
        assert len(win.chord_cloud._chip_pool) == len(pool_ref)
        assert all(a is b for a, b in zip(pool_ref, win.chord_cloud._chip_pool))

        # ExportDialog initializes cleanly
        dlg = ExportDialog(["vocals", "drums"], str(tmp_path), parent=win)
        dlg._select_mode("single", immediate=True)
        assert dlg.get_options()[0] == "single"
        dlg.close()

        # ExportConflictDialog supports Replace, Save with New Name, and Cancel
        from stem_separator.ui.widgets import ExportConflictDialog

        cdlg = ExportConflictDialog(["song_mix.mp3"], "song_mix_copy", is_multi=False, parent=win)
        cdlg._on_replace()
        assert cdlg.get_result()[0] == "replace"
        cdlg.name_edit.setText("my_custom_mix")
        cdlg._on_rename()
        assert cdlg.get_result() == ("rename", "my_custom_mix")
        cdlg._on_cancel()
        assert cdlg.get_result()[0] == "cancel"
        cdlg.close()

        # Verify _is_busy() blocks dropEvent during export and PlainText protects labels
        from PySide6.QtCore import Qt

        assert win.mixer_title_label.textFormat() == Qt.TextFormat.PlainText
        assert win.mixer_meta_label.textFormat() == Qt.TextFormat.PlainText
        assert win.hero_title_label.textFormat() == Qt.TextFormat.PlainText
        assert win.credit_label.textInteractionFlags() == Qt.TextInteractionFlag.LinksAccessibleByMouse

        class FakeDropEvent:
            def __init__(self) -> None:
                self.ignored = False

            def ignore(self) -> None:
                self.ignored = True

        win._exporting = True
        ev = FakeDropEvent()
        win.dropEvent(ev)
        assert ev.ignored is True
        win._exporting = False

        app.processEvents()
    finally:
        win.close()


def test_stem_display_order_prioritizes_vocals_first() -> None:
    from stem_separator.ui.main_window import _sort_stem_names

    assert _sort_stem_names(["other", "bass", "drums", "vocals"]) == [
        "vocals",
        "drums",
        "bass",
        "other",
    ]
    assert _sort_stem_names(["piano", "guitar", "other", "bass", "drums", "vocals"]) == [
        "vocals",
        "drums",
        "bass",
        "guitar",
        "piano",
        "other",
    ]
    assert _sort_stem_names(["no_vocals", "vocals"]) == ["vocals", "no_vocals"]


def test_export_all_stems_cleans_up_partial_file_on_failure(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pytest
    import soundfile as sf

    from stem_separator.audio.exporter import export_all_stems

    src = tmp_path / "vocals.wav"
    sf.write(str(src), np.zeros((256, 2), dtype=np.float32), 44100)
    out_dir = tmp_path / "out"

    orig_sf = sf.SoundFile

    class FailingSoundFile:
        def __init__(self, path, mode="r", *args, **kwargs):
            self._inner = orig_sf(path, mode, *args, **kwargs)
            self._is_write = mode == "w"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def write(self, data):
            raise OSError("Simulated disk full")

    with patch.object(sf, "SoundFile", side_effect=FailingSoundFile):
        with pytest.raises(OSError, match="Simulated disk full"):
            export_all_stems({"vocals": src}, out_dir, fmt="wav24")

    assert not (out_dir / "vocals.wav").exists()
