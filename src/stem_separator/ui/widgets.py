"""Reusable dark-mode PySide6 widgets for drop-zone import and stem mixer strips."""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from stem_separator.ui.theme import get_stem_color


def compute_waveform_peaks(audio: np.ndarray, num_bins: int = 160) -> np.ndarray:
    """Downsample stereo/mono audio into normalized peak amplitudes (0..1) for drawing."""
    if audio.size == 0 or num_bins <= 0:
        return np.zeros(num_bins, dtype=np.float32)
    mono = np.abs(audio.mean(axis=1) if audio.ndim == 2 else audio)
    edges = np.linspace(0, len(mono), num_bins + 1, dtype=np.int64)
    peaks = np.zeros(num_bins, dtype=np.float32)
    for i in range(num_bins):
        start, end = edges[i], edges[i + 1]
        if end > start:
            peaks[i] = float(np.max(mono[start:end]))
    max_val = float(np.max(peaks))
    if max_val > 1e-6:
        peaks /= max_val
    return peaks


class WaveformWidget(QWidget):
    """Custom QPainter dark-mode waveform with playhead and click-to-seek (SRS FR-3.4)."""

    seek_requested = Signal(float)  # normalized ratio 0.0..1.0

    def __init__(self, accent_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent = QColor(accent_hex)
        self._dim = QColor(accent_hex)
        self._dim.setAlpha(75)
        self._peaks = np.zeros(160, dtype=np.float32)
        self._progress = 0.0
        self.setMinimumHeight(64)
        self.setMaximumHeight(88)
        self.setMinimumWidth(180)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_peaks(self, peaks: np.ndarray) -> None:
        self._peaks = peaks
        self.update()

    def set_progress(self, ratio: float) -> None:
        self._progress = max(0.0, min(1.0, float(ratio)))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.width() > 0:
            ratio = max(0.0, min(1.0, event.position().x() / self.width()))
            self._progress = ratio
            self.seek_requested.emit(ratio)
            self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        mid_y = h / 2.0

        # Subtle dark lane background
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0e1116"))
        painter.drawRoundedRect(QRectF(0.0, 0.0, w, h), 6.0, 6.0)

        n = len(self._peaks)
        if n > 0:
            step = w / n
            bar_w = max(1.5, step * 0.62)
            playhead_x = self._progress * w
            max_bar_h = h * 0.80

            for i, amp in enumerate(self._peaks):
                x = i * step + (step - bar_w) * 0.5
                bar_h = max(2.0, float(amp) * max_bar_h)
                rect = QRectF(x, mid_y - bar_h / 2.0, bar_w, bar_h)
                painter.setBrush(self._accent if x <= playhead_x else self._dim)
                painter.drawRoundedRect(rect, 1.0, 1.0)

            # Crisp playhead line
            painter.setBrush(QColor("#e8ecf2"))
            painter.drawRect(QRectF(max(0.0, playhead_x - 1.0), 2.0, 2.0, h - 4.0))

        painter.end()


def draw_app_badge(painter: QPainter, size: float, show_border: bool = False) -> None:
    """Render the Stem Separator rounded obsidian-indigo waveform badge icon."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = size / 76.0

    # Soft rounded obsidian-indigo badge (borderless by default)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#171c2b"))
    painter.drawRoundedRect(QRectF(2.0 * scale, 2.0 * scale, 72.0 * scale, 72.0 * scale), 22.0 * scale, 22.0 * scale)

    if show_border:
        painter.setPen(QColor(108, 140, 255, 130))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(2.5 * scale, 2.5 * scale, 71.0 * scale, 71.0 * scale), 22.0 * scale, 22.0 * scale)

    # Centered equalizer waveform bars
    bars = [16.0, 30.0, 42.0, 26.0, 36.0, 20.0]
    bar_w = 5.0 * scale
    gap = 4.5 * scale
    total_w = len(bars) * bar_w + (len(bars) - 1) * gap
    start_x = (size - total_w) / 2.0
    mid_y = size / 2.0

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#829eff"))
    for idx, h in enumerate(bars):
        bar_h = h * scale
        x = start_x + idx * (bar_w + gap)
        painter.drawRoundedRect(QRectF(x, mid_y - bar_h / 2.0, bar_w, bar_h), 2.5 * scale, 2.5 * scale)


def create_app_icon() -> QIcon:
    """Build a crisp multi-size QIcon using the app's waveform badge."""
    icon = QIcon()
    for px in (32, 64, 128, 256):
        pixmap = QPixmap(px, px)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        draw_app_badge(painter, float(px))
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def make_ui_icon(kind: str, color_hex: str = "#e8ecf2", size: int = 18) -> QIcon:
    """Draw crisp vector-style UI icons ('back', 'stems', 'split', 'play', 'pause', 'stop') with QPainter."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    s = float(size)

    if kind == "back":
        p.drawLine(QPointF(s * 0.72, s * 0.50), QPointF(s * 0.28, s * 0.50))
        p.drawLine(QPointF(s * 0.46, s * 0.30), QPointF(s * 0.26, s * 0.50))
        p.drawLine(QPointF(s * 0.46, s * 0.70), QPointF(s * 0.26, s * 0.50))
    elif kind == "stems":
        for y_ratio, knob_x in ((0.28, 0.38), (0.50, 0.66), (0.72, 0.46)):
            y = s * y_ratio
            p.drawLine(QPointF(s * 0.18, y), QPointF(s * 0.82, y))
            p.setBrush(QColor(color_hex))
            p.drawEllipse(QPointF(s * knob_x, y), s * 0.08, s * 0.08)
    elif kind == "split":
        bars = [(0.22, 0.34), (0.36, 0.64), (0.50, 0.82), (0.64, 0.56), (0.78, 0.38)]
        for x_ratio, h_ratio in bars:
            x = s * x_ratio
            half_h = (s * h_ratio) * 0.5
            p.drawLine(QPointF(x, s * 0.5 - half_h), QPointF(x, s * 0.5 + half_h))
    elif kind == "play":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_hex))
        path = QPainterPath()
        path.moveTo(s * 0.28, s * 0.20)
        path.lineTo(s * 0.80, s * 0.50)
        path.lineTo(s * 0.28, s * 0.80)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "pause":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_hex))
        p.drawRect(QRectF(s * 0.25, s * 0.20, s * 0.18, s * 0.60))
        p.drawRect(QRectF(s * 0.57, s * 0.20, s * 0.18, s * 0.60))
    elif kind == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_hex))
        p.drawRect(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52))
    elif kind == "reset":
        # Clean circular reset arrow
        p.drawArc(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64), 40 * 16, 285 * 16)
        p.drawLine(QPointF(s * 0.72, s * 0.22), QPointF(s * 0.80, s * 0.36))
        p.drawLine(QPointF(s * 0.72, s * 0.22), QPointF(s * 0.56, s * 0.26))

    p.end()
    return QIcon(pixmap)


def make_stem_pixmap(stem_name: str, color_hex: str, size: int = 20) -> QPixmap:
    """Draw a minimal custom vector icon representing each stem type."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    s = float(size)
    key = stem_name.lower()

    if key == "vocals":
        # Microphone capsule + stand
        p.drawRoundedRect(QRectF(s * 0.34, s * 0.12, s * 0.32, s * 0.44), s * 0.16, s * 0.16)
        p.drawArc(QRectF(s * 0.22, s * 0.32, s * 0.56, s * 0.38), 0, -180 * 16)
        p.drawLine(QPointF(s * 0.50, s * 0.70), QPointF(s * 0.50, s * 0.88))
        p.drawLine(QPointF(s * 0.34, s * 0.88), QPointF(s * 0.66, s * 0.88))
    elif key == "drums":
        # Drum circle + drumsticks
        p.drawEllipse(QPointF(s * 0.50, s * 0.56), s * 0.30, s * 0.30)
        p.drawLine(QPointF(s * 0.18, s * 0.18), QPointF(s * 0.48, s * 0.46))
        p.drawLine(QPointF(s * 0.82, s * 0.18), QPointF(s * 0.52, s * 0.46))
    elif key == "bass":
        # Low-end waveform / speaker cone
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.36, s * 0.36)
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.14, s * 0.14)
    elif key == "guitar":
        # Acoustic/electric guitar body + neck
        p.drawEllipse(QPointF(s * 0.36, s * 0.66), s * 0.22, s * 0.20)
        p.drawLine(QPointF(s * 0.50, s * 0.50), QPointF(s * 0.82, s * 0.18))
        p.drawLine(QPointF(s * 0.76, s * 0.14), QPointF(s * 0.86, s * 0.24))
    elif key == "piano":
        # Piano keys rectangle
        p.drawRect(QRectF(s * 0.14, s * 0.22, s * 0.72, s * 0.56))
        p.drawLine(QPointF(s * 0.38, s * 0.22), QPointF(s * 0.38, s * 0.78))
        p.drawLine(QPointF(s * 0.62, s * 0.22), QPointF(s * 0.62, s * 0.78))
        p.setBrush(QColor(color_hex))
        p.drawRect(QRectF(s * 0.32, s * 0.22, s * 0.12, s * 0.32))
        p.drawRect(QRectF(s * 0.56, s * 0.22, s * 0.12, s * 0.32))
    else:
        # Music note for Other / No Vocals
        p.drawLine(QPointF(s * 0.42, s * 0.20), QPointF(s * 0.42, s * 0.74))
        p.drawLine(QPointF(s * 0.78, s * 0.14), QPointF(s * 0.78, s * 0.68))
        p.drawLine(QPointF(s * 0.42, s * 0.20), QPointF(s * 0.78, s * 0.14))
        p.setBrush(QColor(color_hex))
        p.drawEllipse(QPointF(s * 0.32, s * 0.76), s * 0.12, s * 0.09)
        p.drawEllipse(QPointF(s * 0.68, s * 0.70), s * 0.12, s * 0.09)

    p.end()
    return pixmap


class _HoverColorButton(QPushButton):
    """Flat checkable button that smoothly transitions to hover_hex after a 0.1s delay."""

    def __init__(self, text: str, hover_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setFixedSize(32, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._base_bg = QColor("#181c23")
        self._active_bg = QColor(hover_hex)
        self._base_fg = QColor("#e8ecf2")
        self._active_fg = QColor("#0b0d12")
        self._t = 0.0
        self._target = 0.0
        self._delay_ticks = 0
        self._hovered = False
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._step)
        self.toggled.connect(self._on_toggled)
        self._apply_style()

    def _on_toggled(self, checked: bool) -> None:
        self._target = 1.0 if (checked or self._hovered) else 0.0
        self._delay_ticks = 0
        if not self._timer.isActive():
            self._timer.start()

    def enterEvent(self, event: object) -> None:
        self._hovered = True
        if not self.isChecked():
            self._target = 1.0
            self._delay_ticks = 6  # 0.1s delay
            if not self._timer.isActive():
                self._timer.start()

    def leaveEvent(self, event: object) -> None:
        self._hovered = False
        if not self.isChecked():
            self._target = 0.0
            self._delay_ticks = 0
            if not self._timer.isActive():
                self._timer.start()

    def _step(self) -> None:
        if self._delay_ticks > 0:
            self._delay_ticks -= 1
            return
        diff = self._target - self._t
        if abs(diff) <= 0.01:
            self._t = self._target
            self._timer.stop()
        else:
            self._t += diff * 0.22
        self._apply_style()

    @staticmethod
    def _lerp_color(a: QColor, b: QColor, t: float) -> str:
        r = int(round(a.red() + (b.red() - a.red()) * t))
        g = int(round(a.green() + (b.green() - a.green()) * t))
        bl = int(round(a.blue() + (b.blue() - a.blue()) * t))
        return f"rgb({r}, {g}, {bl})"

    def _apply_style(self) -> None:
        bg = self._lerp_color(self._base_bg, self._active_bg, self._t)
        fg = self._lerp_color(self._base_fg, self._active_fg, self._t)
        self.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: none; border-radius: 0px; "
            "padding: 0px; font-weight: 600; font-size: 11px; }"
        )


class ChordCloudPanel(QFrame):
    """Floating dark cloud panel displaying all chords in a 4-column grid with live highlight."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet(
            "ChordCloudPanel { background-color: #14181e; border: 1px solid #262c36; }"
        )
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 14)
        self._layout.setHorizontalSpacing(10)
        self._layout.setVerticalSpacing(10)
        self._chips: dict[str, QLabel] = {}
        self._active_chord = ""

    def set_chords(self, chords: list[str], active_chord: str = "") -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._chips.clear()

        unique: list[str] = []
        for ch in chords:
            if ch not in unique:
                unique.append(ch)

        if not unique:
            empty = QLabel("No chords detected yet.")
            empty.setStyleSheet("color: #8c96a6; font-size: 13px; background: transparent;")
            self._layout.addWidget(empty, 0, 0)
            return

        cols = 4
        for idx, chord in enumerate(unique):
            lbl = QLabel(chord)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(72, 38)
            self._chips[chord] = lbl
            self._layout.addWidget(lbl, idx // cols, idx % cols)

        self.set_active_chord(active_chord)

    def set_active_chord(self, active_chord: str) -> None:
        self._active_chord = active_chord
        for chord, lbl in self._chips.items():
            if chord == active_chord:
                lbl.setStyleSheet(
                    "background-color: #6c8cff; color: #0b0d12; font-weight: 700; "
                    "font-size: 14px; padding: 8px 14px; border: none;"
                )
            else:
                lbl.setStyleSheet(
                    "background-color: #1b2029; color: #cbd5e1; font-weight: 500; "
                    "font-size: 14px; padding: 8px 14px; border: none;"
                )


class ScatteredIconsBackground(QWidget):
    """Subtle wallpaper of scattered, rotated stem icons behind the main canvas."""

    def __init__(self, seed: int = 7, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._seed = seed
        self._items = self._generate_items(seed)

    @staticmethod
    def _generate_items(seed: int) -> list[tuple[str, str, float, float, int, float, float]]:
        import random

        rng = random.Random(seed)
        stems = (
            ("vocals", "#f472b6"),
            ("drums", "#fb923c"),
            ("bass", "#34d399"),
            ("guitar", "#a78bfa"),
            ("piano", "#facc15"),
            ("other", "#94a3b8"),
        )
        items: list[tuple[str, str, float, float, int, float, float]] = []
        cols, rows = 6, 4
        cell_w = 1.0 / cols
        cell_h = 1.0 / rows
        idx = 0
        for row in range(rows):
            for col in range(cols):
                name, color = stems[idx % len(stems)]
                idx += 1
                x_ratio = (col + rng.uniform(0.22, 0.78)) * cell_w
                y_ratio = (row + rng.uniform(0.22, 0.78)) * cell_h
                size = rng.randint(32, 64)
                angle = rng.uniform(-38.0, 38.0)
                opacity = rng.uniform(0.08, 0.14)
                items.append((name, color, x_ratio, y_ratio, size, angle, opacity))
        return items

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w = float(self.width())
        h = float(self.height())
        if w <= 0 or h <= 0:
            painter.end()
            return

        for name, color, xr, yr, size, angle, opacity in self._items:
            pix = make_stem_pixmap(name, color, size)
            painter.save()
            painter.setOpacity(opacity)
            painter.translate(xr * w, yr * h)
            painter.rotate(angle)
            painter.drawPixmap(-size // 2, -size // 2, pix)
            painter.restore()

        painter.end()


class GlowArtWidget(QWidget):
    """Album art / app icon badge with a soft ambient radial glow behind it."""

    def __init__(self, art_size: int = 148, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._art_size = art_size
        self._glow_pad = 52
        total = art_size + self._glow_pad * 2
        self.setFixedSize(total, total)
        self._pixmap: QPixmap | None = None

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        # Soft diffused ambient indigo/violet radial glow
        glow = QRadialGradient(cx, cy, self._art_size * 0.85)
        glow.setColorAt(0.0, QColor(124, 147, 255, 115))
        glow.setColorAt(0.45, QColor(167, 139, 250, 48))
        glow.setColorAt(1.0, QColor(13, 15, 18, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(cx, cy), self._art_size * 0.85, self._art_size * 0.85)

        if self._pixmap is not None and not self._pixmap.isNull():
            x = (self.width() - self._art_size) / 2.0
            y = (self.height() - self._art_size) / 2.0
            rect = QRectF(x, y, float(self._art_size), float(self._art_size))
            path = QPainterPath()
            path.addRoundedRect(rect, 24.0, 24.0)
            painter.save()
            painter.setClipPath(path)
            painter.drawPixmap(rect.toRect(), self._pixmap)
            painter.restore()

        painter.end()


class _WaveformFillProgressWidget(QWidget):
    """Wide gradient waveform progress indicator with a living leading-edge pulse."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 88)
        self.setMaximumHeight(104)
        self._percent = 0.0
        self._phase = 0.0
        self._num_bars = 56
        # Natural-looking base waveform envelope
        self._bars = [
            0.22 + 0.68 * abs(math.sin(i * 0.42 + 0.3)) * (0.65 + 0.35 * math.sin(i * 0.17))
            for i in range(self._num_bars)
        ]
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def set_percent(self, percent: float) -> None:
        self._percent = max(0.0, min(100.0, float(percent)))
        self.update()

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._phase += 0.12
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)

        w = float(self.width())
        h = float(self.height())
        mid_y = h / 2.0
        step = w / self._num_bars
        bar_w = max(2.5, step * 0.56)
        fill_x = (self._percent / 100.0) * w

        gradient = QLinearGradient(0.0, 0.0, w, 0.0)
        gradient.setColorAt(0.0, QColor("#6c8cff"))
        gradient.setColorAt(0.55, QColor("#a78bfa"))
        gradient.setColorAt(1.0, QColor("#f472b6"))

        inactive_color = QColor("#252b36")

        for i, amp in enumerate(self._bars):
            x = i * step + (step - bar_w) * 0.5
            pulse = 1.0 + 0.14 * math.sin(self._phase - i * 0.32)
            bar_h = max(6.0, min(h * 0.86, amp * h * 0.78 * pulse))
            rect = QRectF(x, mid_y - bar_h / 2.0, bar_w, bar_h)
            if x + bar_w * 0.5 <= fill_x:
                painter.setBrush(gradient)
            else:
                painter.setBrush(inactive_color)
            painter.drawRoundedRect(rect, bar_w * 0.5, bar_w * 0.5)

        painter.end()


class ProcessingWidget(QFrame):
    """Friendly waveform-fill processing card shown while stems are being separated."""

    cancel_clicked = Signal()

    STAGE_MESSAGES: dict[str, tuple[str, ...]] = {
        "prep": (
            "Warming up the studio desk...",
            "Reading your track's DNA...",
            "Tuning the sample clock for precision...",
            "Checking audio headroom and balance...",
        ),
        "model": (
            "Waking up the neural audio engine...",
            "Loading studio separation models...",
            "Calibrating frequency filters...",
            "Preparing the acoustic microscope...",
        ),
        "separate": (
            "Listening to every frequency layer...",
            "Peeling vocals away from the instruments...",
            "Carving out crisp drums and percussion...",
            "Sculpting the low-end bassline...",
            "Untangling melodies and harmonies...",
            "Separating room ambience from the lead...",
            "Isolating transients and fine details...",
            "Balancing stereo width across stems...",
            "Keeping every note in phase alignment...",
            "Polishing your individual tracks...",
            "Refining vocal clarity and edges...",
            "Giving every instrument its own space...",
        ),
        "finalize": (
            "Writing clean studio-grade stem files...",
            "Double-checking sync across all stems...",
            "Wrapping up your final mix...",
            "Almost ready — setting up your mixer...",
        ),
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._stage = "prep"
        self._shown_messages: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(48, 56, 48, 56)
        layout.setSpacing(14)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.title_label = QLabel("Separating your track")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(
            "font-size: 20px; font-weight: 600; color: #eef1f6; background: transparent;"
        )

        self.waveform_progress = _WaveformFillProgressWidget()
        self.waveform_progress.setMaximumWidth(560)

        self.percent_label = QLabel("0%")
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.percent_label.setStyleSheet(
            "font-size: 15px; font-weight: 600; color: #a78bfa; background: transparent;"
        )

        self.message_label = QLabel("Warming up the studio desk...")
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message_label.setStyleSheet("font-size: 13px; color: #8c96a6; background: transparent;")

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setFixedWidth(120)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.cancel_clicked.emit)

        layout.addWidget(self.title_label)
        layout.addSpacing(6)
        layout.addWidget(self.waveform_progress)
        layout.addWidget(self.percent_label)
        layout.addWidget(self.message_label)
        layout.addSpacing(12)
        layout.addWidget(self.cancel_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        self._msg_timer = QTimer(self)
        self._msg_timer.setInterval(3200)
        self._msg_timer.timeout.connect(self._next_message)

    def _infer_stage(self, raw_message: str, percent: float) -> str:
        low = raw_message.lower()
        if "validat" in low or "normaliz" in low or "starting" in low:
            return "prep"
        if "load" in low or "model" in low or "download" in low or "selected" in low:
            return "model"
        if percent >= 92.0 or "saving" in low or "complete" in low or "writing" in low:
            return "finalize"
        return "separate"

    def _pick_unique_message(self, stage: str) -> str | None:
        pool = self.STAGE_MESSAGES.get(stage, self.STAGE_MESSAGES["separate"])
        for msg in pool:
            if msg not in self._shown_messages:
                self._shown_messages.add(msg)
                return msg
        # Fall back to any unshown message across all stages without ever repeating
        for msgs in self.STAGE_MESSAGES.values():
            for msg in msgs:
                if msg not in self._shown_messages:
                    self._shown_messages.add(msg)
                    return msg
        return None

    def update_from_backend(self, percent: float, raw_message: str) -> None:
        self.set_percent(percent)
        next_stage = self._infer_stage(raw_message, percent)
        if next_stage != self._stage:
            self._stage = next_stage
            msg = self._pick_unique_message(self._stage)
            if msg:
                self.message_label.setText(msg)

    def set_percent(self, percent: float) -> None:
        self.waveform_progress.set_percent(percent)
        self.percent_label.setText(f"{int(round(max(0.0, min(100.0, percent))))}%")

    def start(self) -> None:
        self._stage = "prep"
        self._shown_messages.clear()
        self.cancel_btn.setEnabled(True)
        self.set_percent(0.0)
        first = self._pick_unique_message("prep")
        if first:
            self.message_label.setText(first)
        self.waveform_progress.start()
        self._msg_timer.start()

    def stop(self) -> None:
        self.waveform_progress.stop()
        self._msg_timer.stop()

    def _next_message(self) -> None:
        msg = self._pick_unique_message(self._stage)
        if msg:
            self.message_label.setText(msg)


class _UploadIconWidget(QWidget):
    """Minimalistic custom QPainter audio-bars badge icon with smooth delayed hover glow."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._badge_size = 152  # Balanced hero size matching screen 2
        self._glow_pad = 100
        total = self._badge_size + self._glow_pad * 2
        self.setFixedSize(total, total)
        self._target_glow = 0.0
        self._glow_intensity = 0.0
        self._delay_ticks = 0
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_glow)

    def set_glow(self, active: bool) -> None:
        self._target_glow = 1.0 if active else 0.0
        # 0.1s delay before the glow starts blooming in
        self._delay_ticks = 6 if active and self._glow_intensity < 0.05 else 0
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def _step_glow(self) -> None:
        if self._delay_ticks > 0:
            self._delay_ticks -= 1
            return
        speed = 0.065 if self._target_glow > self._glow_intensity else 0.045
        diff = self._target_glow - self._glow_intensity
        if abs(diff) <= 0.008:
            self._glow_intensity = self._target_glow
            self._anim_timer.stop()
        else:
            self._glow_intensity += diff * (speed * 2.2)
        self.update()

    def enterEvent(self, event: object) -> None:
        self.set_glow(True)

    def leaveEvent(self, event: object) -> None:
        self.set_glow(False)

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._glow_intensity > 0.01:
            cx = self.width() / 2.0
            cy = self.height() / 2.0
            max_r = min(cx, cy) - 2.0
            radius = min(max_r, self._badge_size * (0.75 + 0.30 * self._glow_intensity))
            glow = QRadialGradient(cx, cy, radius)
            glow.setColorAt(0.0, QColor(124, 147, 255, int(125 * self._glow_intensity)))
            glow.setColorAt(0.45, QColor(167, 139, 250, int(52 * self._glow_intensity)))
            glow.setColorAt(0.85, QColor(13, 15, 18, 0))
            glow.setColorAt(1.0, QColor(13, 15, 18, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(cx, cy), radius, radius)

        painter.translate(float(self._glow_pad), float(self._glow_pad))
        draw_app_badge(painter, float(self._badge_size), show_border=False)
        painter.end()


class DropZoneWidget(QFrame):
    """Minimalistic full-window landing drop zone (SRS FR-1.3)."""

    file_dropped = Signal(str)
    browse_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setMinimumSize(460, 300)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(40, 48, 40, 48)
        layout.setSpacing(12)

        self.icon_widget = _UploadIconWidget()
        layout.addWidget(self.icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        self.title_label = QLabel("Drop your audio file")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(
            "font-size: 22px; font-weight: 600; color: #eef1f6; background: transparent;"
        )

        layout.addSpacing(4)
        layout.addWidget(self.title_label)

    def set_selected_file(self, path: Path) -> None:
        self.title_label.setText(path.name)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.browse_clicked.emit()

    def _set_drag_active(self, active: bool) -> None:
        self.icon_widget.set_glow(active)
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag_active(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event: object) -> None:
        self._set_drag_active(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = urls[0].toLocalFile()
        if local_path:
            self.file_dropped.emit(local_path)
            event.acceptProposedAction()


class StemStripWidget(QFrame):
    """Per-stem mixer strip with custom QPainter waveform, Volume (0%-150%), Mute, Solo, and Pan."""

    volume_changed = Signal(str, float)
    mute_toggled = Signal(str, bool)
    solo_toggled = Signal(str, bool)
    pan_changed = Signal(str, float)
    seek_requested = Signal(float)

    def __init__(self, stem_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stem_name = stem_name
        self.setObjectName("StemStrip")

        accent = get_stem_color(stem_name)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        color_bar = QFrame()
        color_bar.setFixedSize(4, 38)
        color_bar.setStyleSheet(f"background-color: {accent}; border-radius: 2px; border: none;")

        icon_label = QLabel()
        icon_label.setFixedSize(20, 20)
        icon_label.setPixmap(make_stem_pixmap(stem_name, accent, 20))
        icon_label.setStyleSheet("background: transparent;")

        name_label = QLabel(stem_name.replace("_", " ").title())
        name_label.setFixedWidth(56)
        name_label.setStyleSheet("font-weight: 600; background: transparent;")

        self.mute_btn = _HoverColorButton("M", "#ef5350")
        self.mute_btn.setToolTip("Mute")
        self.mute_btn.toggled.connect(lambda checked: self.mute_toggled.emit(self.stem_name, checked))

        self.solo_btn = _HoverColorButton("S", "#f5b041")
        self.solo_btn.setToolTip("Solo")
        self.solo_btn.toggled.connect(lambda checked: self.solo_toggled.emit(self.stem_name, checked))

        self.waveform = WaveformWidget(accent)
        self.waveform.seek_requested.connect(self.seek_requested.emit)

        vol_box = QVBoxLayout()
        vol_box.setContentsMargins(0, 0, 0, 0)
        vol_box.setSpacing(2)
        vol_label = QLabel("Vol")
        vol_label.setObjectName("Muted")
        vol_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vol_label.setStyleSheet("font-size: 10px; background: transparent;")
        self.vol_slider = QSlider(Qt.Orientation.Vertical)
        self.vol_slider.setRange(0, 150)
        self.vol_slider.setValue(100)
        self.vol_slider.setFixedHeight(44)
        self.vol_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.vol_readout = QLabel("100%")
        self.vol_readout.setFixedWidth(38)
        self.vol_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vol_readout.setObjectName("Muted")
        self.vol_readout.setStyleSheet("font-size: 10px; background: transparent;")
        self.vol_slider.valueChanged.connect(self._on_volume_changed)
        vol_box.addWidget(self.vol_slider, alignment=Qt.AlignmentFlag.AlignCenter)
        vol_box.addWidget(self.vol_readout, alignment=Qt.AlignmentFlag.AlignCenter)

        pan_box = QVBoxLayout()
        pan_box.setContentsMargins(0, 0, 0, 0)
        pan_box.setSpacing(2)
        pan_label = QLabel("Pan")
        pan_label.setObjectName("Muted")
        pan_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pan_label.setStyleSheet("font-size: 10px; background: transparent;")
        self.pan_slider = QSlider(Qt.Orientation.Vertical)
        self.pan_slider.setRange(-100, 100)
        self.pan_slider.setValue(0)
        self.pan_slider.setFixedHeight(44)
        self.pan_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pan_readout = QLabel("C")
        self.pan_readout.setFixedWidth(28)
        self.pan_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pan_readout.setObjectName("Muted")
        self.pan_readout.setStyleSheet("font-size: 10px; background: transparent;")
        self.pan_slider.valueChanged.connect(self._on_pan_changed)
        pan_box.addWidget(self.pan_slider, alignment=Qt.AlignmentFlag.AlignCenter)
        pan_box.addWidget(self.pan_readout, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(color_bar)
        layout.addWidget(icon_label)
        layout.addWidget(name_label)
        layout.addWidget(self.waveform, stretch=1)
        layout.addWidget(self.mute_btn)
        layout.addWidget(self.solo_btn)
        layout.addSpacing(6)
        layout.addWidget(vol_label)
        layout.addLayout(vol_box)
        layout.addSpacing(4)
        layout.addWidget(pan_label)
        layout.addLayout(pan_box)

    def set_waveform_peaks(self, peaks: np.ndarray) -> None:
        self.waveform.set_peaks(peaks)

    def set_playhead_progress(self, ratio: float) -> None:
        self.waveform.set_progress(ratio)

    def _on_volume_changed(self, value: int) -> None:
        self.vol_readout.setText(f"{value}%")
        self.volume_changed.emit(self.stem_name, value / 100.0)

    def _on_pan_changed(self, value: int) -> None:
        if value == 0:
            self.pan_readout.setText("C")
        elif value < 0:
            self.pan_readout.setText(f"L{-value}")
        else:
            self.pan_readout.setText(f"R{value}")
        self.pan_changed.emit(self.stem_name, value / 100.0)
