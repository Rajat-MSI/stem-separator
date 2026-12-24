"""Unit tests for Stage 4 dark-mode theme and UI metadata."""

from __future__ import annotations

from stem_separator.ui.theme import DARK_QSS, PALETTE, STEM_COLORS, get_stem_color


def test_dark_palette_and_qss_defined() -> None:
    assert PALETTE["bg_root"].startswith("#")
    assert PALETTE["bg_surface"].startswith("#")
    assert "QMainWindow" in DARK_QSS
    assert "DropZone" in DARK_QSS
    assert "DeviceBadge" in DARK_QSS


def test_stem_colors_and_fallback() -> None:
    assert get_stem_color("vocals") == STEM_COLORS["vocals"]
    assert get_stem_color("DRUMS") == STEM_COLORS["drums"]
    assert get_stem_color("unknown_stem") == PALETTE["accent"]
