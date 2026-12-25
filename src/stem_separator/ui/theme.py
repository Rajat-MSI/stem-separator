"""Minimalistic always-dark theme and QSS stylesheet (SRS FR-5.1)."""

from __future__ import annotations

PALETTE = {
    "bg_root": "#0d0f12",
    "bg_surface": "#14181e",
    "bg_elevated": "#1b2029",
    "border": "#262c36",
    "border_hover": "#3a4454",
    "text_primary": "#e8ecf2",
    "text_secondary": "#8c96a6",
    "accent": "#6c8cff",
    "accent_hover": "#829eff",
    "danger": "#ef5350",
    "success": "#3ddc97",
    "warning": "#f5b041",
}

STEM_COLORS: dict[str, str] = {
    "vocals": "#f472b6",     # Soft rose
    "no_vocals": "#60a5fa",  # Sky blue
    "drums": "#fb923c",      # Amber orange
    "bass": "#34d399",       # Emerald
    "guitar": "#a78bfa",     # Violet
    "piano": "#facc15",      # Gold
    "other": "#94a3b8",      # Slate
}


def get_stem_color(stem_name: str) -> str:
    """Return the dark-mode accent hex color for a given stem name."""
    return STEM_COLORS.get(stem_name.lower(), PALETTE["accent"])


DARK_QSS = f"""
QWidget {{
    background-color: {PALETTE["bg_root"]};
    color: {PALETTE["text_primary"]};
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
}}

QMainWindow {{
    background-color: {PALETTE["bg_root"]};
}}

QFrame#Card, QFrame#HeaderBar {{
    background-color: transparent;
    border: none;
}}

QFrame#TransportBar, QFrame#StemStrip {{
    background-color: transparent;
    border: none;
    border-radius: 0px;
}}

QFrame#DropZone {{
    background-color: transparent;
    border: none;
}}

QFrame#DropZone[dragActive="true"] {{
    background-color: transparent;
    border: none;
}}

QLabel#AppTitle {{
    font-size: 17px;
    font-weight: 600;
    color: {PALETTE["text_primary"]};
    background: transparent;
}}

QLabel#Muted {{
    color: {PALETTE["text_secondary"]};
    background: transparent;
}}

QLabel#DeviceBadge {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    color: {PALETTE["success"]};
}}

QPushButton {{
    background-color: #181c23;
    border: none;
    border-radius: 0px;
    padding: 7px 16px;
    color: #e8ecf2;
    font-weight: 500;
}}

QPushButton:pressed {{
    background-color: #13171d;
}}

QPushButton:disabled {{
    color: #555e6e;
    background-color: #14181e;
}}

QPushButton#PrimaryButton {{
    background-color: #181c23;
    border: none;
    border-radius: 0px;
    color: #e8ecf2;
    font-weight: 500;
}}

QPushButton#PrimaryButton:pressed {{
    background-color: #13171d;
}}

QPushButton#DangerButton {{
    background-color: #d9434e;
    border: none;
    border-radius: 0px;
    padding: 7px 20px;
    color: #ffffff;
    font-weight: 500;
}}

QPushButton#DangerButton:pressed {{
    background-color: #b8323c;
}}

QPushButton#ToggleMute:checked {{
    background-color: {PALETTE["danger"]};
    border: none;
    border-radius: 0px;
    color: #0b0d12;
    font-weight: 600;
}}

QPushButton#ToggleSolo:checked {{
    background-color: {PALETTE["warning"]};
    border: none;
    border-radius: 0px;
    color: #0b0d12;
    font-weight: 600;
}}

QComboBox {{
    background-color: #181c23;
    border: none;
    border-radius: 0px;
    padding: 7px 12px;
    min-width: 220px;
    color: #e8ecf2;
}}

QComboBox QAbstractItemView {{
    background-color: #14181e;
    border: 1px solid #262c36;
    color: #e8ecf2;
    selection-background-color: #232934;
    selection-color: #ffffff;
    outline: none;
}}

QProgressBar {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    text-align: center;
    height: 14px;
    font-size: 10px;
}}

QProgressBar::chunk {{
    background-color: {PALETTE["accent"]};
    border-radius: 5px;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {PALETTE["border"]};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {PALETTE["text_primary"]};
    border: none;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}

QSlider::groove:vertical {{
    width: 4px;
    background: {PALETTE["border"]};
    border-radius: 2px;
}}

QSlider::handle:vertical {{
    background: {PALETTE["text_primary"]};
    border: none;
    width: 12px;
    height: 12px;
    margin: 0 -4px;
    border-radius: 6px;
}}

QToolTip {{
    background-color: #181c23;
    color: #e8ecf2;
    border: 1px solid #262c36;
    padding: 4px 8px;
    font-size: 11px;
}}

QScrollArea {{
    border: none;
    background: transparent;
}}
"""
