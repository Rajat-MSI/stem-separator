"""Unit tests for Stage 7 optional extras and core API facade."""

from __future__ import annotations

from pathlib import Path

from stem_separator.config import AppConfig
from stem_separator.core.api import StemSeparatorService
from stem_separator.core.extras import ChordSegment, LyricSegment, _build_triad_templates


def test_triad_templates_shape_and_labels() -> None:
    labels, templates = _build_triad_templates()
    assert len(labels) == 24
    assert templates.shape == (24, 12)
    assert "C" in labels
    assert "Am" in labels


def test_segment_dataclasses() -> None:
    lyric = LyricSegment(start_seconds=1.0, end_seconds=2.5, text="Hello world")
    chord = ChordSegment(start_seconds=0.0, end_seconds=2.0, chord="Am")
    assert lyric.text == "Hello world"
    assert chord.chord == "Am"


def test_core_service_facade_initializes(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "svc_data")
    svc = StemSeparatorService(config=cfg, prefer_gpu=False)
    assert svc.device.device == "cpu"
    assert cfg.cache_dir.is_dir()
    assert cfg.db_path.exists()
    assert svc.library.list_projects() == []
