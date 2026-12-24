"""Unit tests for Stage 6 practice toolkit and SQLite project library."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stem_separator.audio.practice import (
    LoopRegion,
    NOTE_NAMES,
    estimate_key_from_chroma,
    generate_metronome_click,
    transpose_key_label,
)
from stem_separator.storage.library import ProjectLibrary


def test_loop_region_validation_and_frames() -> None:
    loop = LoopRegion(start_seconds=2.0, end_seconds=5.0, enabled=True)
    assert loop.is_valid() is True
    assert loop.to_frames(44100) == (88200, 220500)
    assert LoopRegion(start_seconds=5.0, end_seconds=2.0).is_valid() is False


def test_transpose_key_label() -> None:
    assert transpose_key_label("C major", 2) == "D major"
    assert transpose_key_label("A minor", -2) == "G minor"
    assert transpose_key_label("Bb major", 2) == "C major"
    assert transpose_key_label("B major", 1) == "C major"


def test_generate_metronome_click_shape_and_energy() -> None:
    click = generate_metronome_click(
        bpm=120.0,
        duration_seconds=2.0,
        sample_rate=44100,
        subdivision=1.0,
        count_in_bars=0,
    )
    assert click.shape == (88200, 2)
    assert click.dtype == np.float32
    assert float(np.max(np.abs(click))) > 0.1

    with pytest.raises(ValueError, match="Subdivision"):
        generate_metronome_click(bpm=120.0, duration_seconds=1.0, subdivision=3.0)


def test_estimate_key_from_chroma_major_and_minor() -> None:
    # A# minor triad + scale weights (with dominant F slightly louder than A#)
    asharp_minor = np.array([0.375, 0.372, 0.25, 0.324, 0.248, 0.479, 0.415, 0.385, 0.432, 0.335, 0.455, 0.277])
    assert estimate_key_from_chroma(asharp_minor) == "A# minor"

    # Clear C major chroma profile
    c_major = np.array([1.0, 0.1, 0.5, 0.1, 0.8, 0.5, 0.1, 0.9, 0.1, 0.4, 0.1, 0.4])
    assert estimate_key_from_chroma(c_major) == "C major"

    # Flat chroma fallback returns safely
    assert estimate_key_from_chroma(np.zeros(12)) in {f"{n} major" for n in NOTE_NAMES}


def test_project_library_crud(tmp_path: Path) -> None:
    lib = ProjectLibrary(tmp_path / "library.sqlite")
    created = lib.save_project(
        title="Demo Song",
        source_path=tmp_path / "demo.mp3",
        stem_dir=tmp_path / "stems",
        preset_key="4-stem",
        duration_seconds=185.5,
        bpm=124.0,
        musical_key="E minor",
        mixer_state={"vocals": {"volume": 0.9}},
    )
    assert created.id > 0
    assert created.title == "Demo Song"
    assert created.bpm == 124.0

    fetched = lib.get_project(created.id)
    assert fetched is not None
    assert fetched.musical_key == "E minor"

    lib.update_state(created.id, loop_state={"start": 10.0, "end": 20.0})
    updated = lib.get_project(created.id)
    assert updated is not None
    assert updated.loop_state == {"start": 10.0, "end": 20.0}

    assert len(lib.list_projects()) == 1
    assert lib.delete_project(created.id) is True
    assert lib.get_project(created.id) is None
