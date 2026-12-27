"""Reusable dark-mode PySide6 widgets for drop-zone import and stem mixer strips."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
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
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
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
        self._bg_color = QColor("#0e1116")
        self._playhead_color = QColor("#e8ecf2")
        self._peaks = np.zeros(160, dtype=np.float32)
        self._progress = 0.0
        self._last_playhead_px = -1
        self._dim_pix: QPixmap | None = None
        self._accent_pix: QPixmap | None = None
        self._cache_key: tuple[int, int, float] = (0, 0, 0.0)
        self.setMinimumHeight(64)
        self.setMaximumHeight(88)
        self.setMinimumWidth(180)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_peaks(self, peaks: np.ndarray) -> None:
        self._peaks = peaks
        self._dim_pix = None
        self._accent_pix = None
        self.update()

    def set_progress(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        px = int(clamped * max(1, self.width()))
        if px == self._last_playhead_px and abs(clamped - self._progress) < 1e-4:
            return
        self._progress = clamped
        self._last_playhead_px = px
        self.update()

    def _ensure_bar_cache(self) -> None:
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return
        dpr = float(self.devicePixelRatioF())
        key = (w, h, dpr)
        if self._dim_pix is not None and self._accent_pix is not None and self._cache_key == key:
            return

        self._cache_key = key
        pw = max(1, int(round(w * dpr)))
        ph = max(1, int(round(h * dpr)))

        def _render(color: QColor) -> QPixmap:
            pix = QPixmap(pw, ph)
            pix.setDevicePixelRatio(dpr)
            pix.fill(Qt.GlobalColor.transparent)
            p = QPainter(pix)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            n = len(self._peaks)
            if n > 0:
                wf = float(w)
                hf = float(h)
                mid_y = hf / 2.0
                step = wf / n
                bar_w = max(1.5, step * 0.62)
                max_bar_h = hf * 0.80
                for i, amp in enumerate(self._peaks):
                    x = i * step + (step - bar_w) * 0.5
                    bar_h = max(2.0, float(amp) * max_bar_h)
                    p.drawRoundedRect(QRectF(x, mid_y - bar_h / 2.0, bar_w, bar_h), 1.0, 1.0)
            p.end()
            return pix

        self._dim_pix = _render(self._dim)
        self._accent_pix = _render(self._accent)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._last_playhead_px = -1

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.width() > 0:
            ratio = max(0.0, min(1.0, event.position().x() / self.width()))
            self._progress = ratio
            self._last_playhead_px = int(ratio * self.width())
            self.seek_requested.emit(ratio)
            self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        if w <= 0 or h <= 0:
            painter.end()
            return

        # Subtle dark lane background
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._bg_color)
        painter.drawRoundedRect(QRectF(0.0, 0.0, w, h), 6.0, 6.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        self._ensure_bar_cache()
        if self._dim_pix is not None and self._accent_pix is not None:
            playhead_x = self._progress * w
            painter.drawPixmap(0, 0, self._dim_pix)
            if playhead_x > 0.0:
                painter.save()
                painter.setClipRect(QRectF(0.0, 0.0, playhead_x, h))
                painter.drawPixmap(0, 0, self._accent_pix)
                painter.restore()
            # Crisp playhead line
            painter.setBrush(self._playhead_color)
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
    elif kind == "trash":
        # Minimal trash bin icon
        p.drawLine(QPointF(s * 0.22, s * 0.28), QPointF(s * 0.78, s * 0.28))
        p.drawLine(QPointF(s * 0.40, s * 0.18), QPointF(s * 0.60, s * 0.18))
        p.drawRect(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.54))
        p.drawLine(QPointF(s * 0.42, s * 0.40), QPointF(s * 0.42, s * 0.70))
        p.drawLine(QPointF(s * 0.58, s * 0.40), QPointF(s * 0.58, s * 0.70))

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
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        self.setFont(font)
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
        self.update()

    @staticmethod
    def _lerp_color(a: QColor, b: QColor, t: float) -> QColor:
        r = int(round(a.red() + (b.red() - a.red()) * t))
        g = int(round(a.green() + (b.green() - a.green()) * t))
        bl = int(round(a.blue() + (b.blue() - a.blue()) * t))
        return QColor(r, g, bl)

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        bg = self._lerp_color(self._base_bg, self._active_bg, self._t)
        fg = self._lerp_color(self._base_fg, self._active_fg, self._t)
        painter.fillRect(self.rect(), bg)
        painter.setPen(fg)
        painter.setFont(self.font())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class LibraryPanel(QFrame):
    """Inline 50-50 flat project library panel on the right of the landing screen."""

    project_opened = Signal(object)
    project_deleted = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "LibraryPanel { background-color: transparent; border: none; } "
            "QLabel { background: transparent; color: #e8ecf2; } "
            "QListWidget { background-color: transparent; border: none; color: #e8ecf2; padding: 0px; } "
            "QListWidget::item { padding: 0px; margin-bottom: 6px; background: transparent; }"
        )
        self._trash_icon = make_ui_icon("trash", "#ef5350", 20)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(10)

        self.empty_label = QLabel("No saved tracks yet.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color: #7e8899; font-size: 13px; background: transparent;")
        layout.addWidget(self.empty_label, stretch=1)

        self.list_widget = QListWidget()
        self.list_widget.setSpacing(4)
        layout.addWidget(self.list_widget, stretch=1)

    def set_projects(self, projects: list[object]) -> None:
        self.list_widget.clear()
        for proj in projects:
            secs = max(0, int(getattr(proj, "duration_seconds", 0.0)))
            dur = f"{secs // 60:02d}:{secs % 60:02d}"
            meta_parts = [str(getattr(proj, "preset_key", ""))]
            bpm = getattr(proj, "bpm", None)
            key = getattr(proj, "musical_key", None)
            if bpm:
                meta_parts.append(f"{bpm} BPM")
            if key:
                meta_parts.append(str(key))
            meta_parts.append(dur)

            row_widget = QFrame()
            row_widget.setStyleSheet("QFrame { background-color: #181c23; border: none; }")
            row_widget.setCursor(Qt.CursorShape.PointingHandCursor)
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(20, 16, 16, 16)
            row_layout.setSpacing(14)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(6)

            title_lbl = QLabel(str(getattr(proj, "title", "Untitled")))
            title_lbl.setTextFormat(Qt.TextFormat.PlainText)
            title_lbl.setStyleSheet("font-size: 17px; font-weight: 600; color: #e8ecf2; background: transparent;")
            meta_lbl = QLabel("  •  ".join(p for p in meta_parts if p))
            meta_lbl.setTextFormat(Qt.TextFormat.PlainText)
            meta_lbl.setStyleSheet("font-size: 13px; color: #8c96a6; background: transparent;")
            text_col.addWidget(title_lbl)
            text_col.addWidget(meta_lbl)

            # Direct click anywhere on row opens the track
            row_widget.mousePressEvent = lambda ev, p=proj: (  # type: ignore[method-assign]
                self.project_opened.emit(p) if ev.button() == Qt.MouseButton.LeftButton else None
            )

            proj_id = int(getattr(proj, "id", 0))
            del_btn = QPushButton()
            del_btn.setIcon(self._trash_icon)
            del_btn.setIconSize(QSize(20, 20))
            del_btn.setFixedSize(40, 40)
            del_btn.setToolTip("Delete track")
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")
            del_btn.clicked.connect(lambda _=False, pid=proj_id: self.project_deleted.emit(pid))

            row_layout.addLayout(text_col, stretch=1)
            row_layout.addWidget(del_btn)

            item = QListWidgetItem()
            item.setSizeHint(QSize(0, 88))
            self.list_widget.addItem(item)
            self.list_widget.setItemWidget(item, row_widget)

        has_items = bool(projects)
        self.empty_label.setVisible(not has_items)
        self.list_widget.setVisible(has_items)


class LibraryDialog(QDialog):
    """Dark flat dialog listing previously separated tracks saved in SQLite (SRS FR-5.2)."""

    def __init__(self, projects: list[object], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Project Library")
        self.setModal(True)
        self.resize(560, 420)
        self._projects = list(projects)
        self.selected_project: Optional[object] = None
        self.deleted_ids: list[int] = []
        self.setStyleSheet(
            "QDialog { background-color: #0d0f12; color: #e8ecf2; } "
            "QLabel { background: transparent; color: #e8ecf2; } "
            "QListWidget { background-color: #14181e; border: none; color: #e8ecf2; padding: 6px; } "
            "QListWidget::item { padding: 10px 12px; } "
            "QListWidget::item:selected { background-color: #232934; color: #ffffff; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("Project Library")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(title)

        self.list_widget = QListWidget()
        self.list_widget.setCursor(Qt.CursorShape.PointingHandCursor)
        self.list_widget.itemDoubleClicked.connect(lambda _: self._on_open())
        layout.addWidget(self.list_widget, stretch=1)

        self._populate()

        btn_row = QHBoxLayout()
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("DangerButton")
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.clicked.connect(self._on_delete)

        close_btn = QPushButton("Close")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.reject)

        self.open_btn = QPushButton("Open")
        self.open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn.clicked.connect(self._on_open)

        btn_row.addWidget(self.delete_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        btn_row.addWidget(self.open_btn)
        layout.addLayout(btn_row)

        has_items = bool(self._projects)
        self.open_btn.setEnabled(has_items)
        self.delete_btn.setEnabled(has_items)

    def _populate(self) -> None:
        self.list_widget.clear()
        for proj in self._projects:
            secs = max(0, int(getattr(proj, "duration_seconds", 0.0)))
            dur = f"{secs // 60:02d}:{secs % 60:02d}"
            meta_parts = [str(getattr(proj, "preset_key", ""))]
            bpm = getattr(proj, "bpm", None)
            key = getattr(proj, "musical_key", None)
            if bpm:
                meta_parts.append(f"{bpm} BPM")
            if key:
                meta_parts.append(str(key))
            meta_parts.append(dur)
            text = f"{getattr(proj, 'title', 'Untitled')}\n{'  •  '.join(p for p in meta_parts if p)}"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, proj)
            self.list_widget.addItem(item)
        if self._projects:
            self.list_widget.setCurrentRow(0)

    def _on_open(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        self.selected_project = item.data(Qt.ItemDataRole.UserRole)
        self.accept()

    def _on_delete(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        proj = item.data(Qt.ItemDataRole.UserRole)
        proj_id = int(getattr(proj, "id", 0))
        if proj_id > 0:
            self.deleted_ids.append(proj_id)
        row = self.list_widget.row(item)
        self.list_widget.takeItem(row)
        self._projects = [p for p in self._projects if int(getattr(p, "id", 0)) != proj_id]
        has_items = bool(self._projects)
        self.open_btn.setEnabled(has_items)
        self.delete_btn.setEnabled(has_items)


class ExportDialog(QDialog):
    """Frameless dark studio dialog for exporting stems or the custom mix (SRS FR-5.3)."""

    def __init__(
        self,
        stem_names: list[str],
        default_dir: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setFixedWidth(490)
        self._mode = "all"
        self.setStyleSheet(
            "QDialog { background-color: #0f1217; color: #e8ecf2; border: 1px solid #262c36; } "
            "QLabel { background: transparent; color: #e8ecf2; } "
            "QLineEdit { background-color: #181c23; border: none; padding: 8px 12px; color: #e8ecf2; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("Export Audio")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #eef1f6;")
        layout.addWidget(title)
        layout.addSpacing(2)

        # 3 clickable mode cards with unmistakable active highlight
        self._mode_cards: dict[str, tuple[QFrame, QLabel]] = {}
        card_specs = (
            ("all", "All Stems", "Separate audio file for each stem"),
            ("mix", "Custom Mix", "Current mixer, key & tempo applied"),
            ("single", "Single Stem", "Export just one isolated stem"),
        )
        for key, heading, desc in card_specs:
            card = QFrame()
            card.setObjectName("ModeCard")
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            c_layout = QHBoxLayout(card)
            c_layout.setContentsMargins(14, 11, 14, 11)
            c_layout.setSpacing(12)

            dot = QLabel()
            dot.setFixedSize(12, 12)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(2)
            h_lbl = QLabel(heading)
            h_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #eef1f6;")
            d_lbl = QLabel(desc)
            d_lbl.setStyleSheet("font-size: 11px; color: #8c96a6;")
            text_col.addWidget(h_lbl)
            text_col.addWidget(d_lbl)

            c_layout.addWidget(dot)
            c_layout.addLayout(text_col, stretch=1)
            card.mousePressEvent = lambda _ev, k=key: self._select_mode(k)  # type: ignore[method-assign]
            self._mode_cards[key] = (card, dot)
            layout.addWidget(card)

        # Stem selector (visible only when Single Stem is active, space retained so panel never resizes)
        self.stem_row_widget = QWidget()
        sp = self.stem_row_widget.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.stem_row_widget.setSizePolicy(sp)
        s_row = QHBoxLayout(self.stem_row_widget)
        s_row.setContentsMargins(0, 0, 0, 0)
        s_lbl = QLabel("Stem")
        s_lbl.setFixedWidth(72)
        s_lbl.setStyleSheet("color: #8c96a6;")
        self.stem_combo = QComboBox()
        self.stem_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for name in stem_names:
            self.stem_combo.addItem(name.replace("_", " ").title(), userData=name)
        s_row.addWidget(s_lbl)
        s_row.addWidget(self.stem_combo, stretch=1)
        layout.addWidget(self.stem_row_widget)

        # Format selector
        fmt_row = QHBoxLayout()
        fmt_label = QLabel("Format")
        fmt_label.setFixedWidth(72)
        fmt_label.setStyleSheet("color: #8c96a6;")
        self.format_combo = QComboBox()
        self.format_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for key, label in (
            ("mp3", "MP3 (320 kbps)"),
            ("wav24", "WAV (24-bit)"),
            ("wav16", "WAV (16-bit)"),
            ("flac", "FLAC"),
            ("ogg", "OGG Vorbis"),
        ):
            self.format_combo.addItem(label, userData=key)
        fmt_row.addWidget(fmt_label)
        fmt_row.addWidget(self.format_combo, stretch=1)
        layout.addLayout(fmt_row)

        # Output folder
        dir_row = QHBoxLayout()
        dir_label = QLabel("Folder")
        dir_label.setFixedWidth(72)
        dir_label.setStyleSheet("color: #8c96a6;")
        self.dir_edit = QLineEdit(default_dir)
        browse_btn = QPushButton("Browse")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(dir_label)
        dir_row.addWidget(self.dir_edit, stretch=1)
        dir_row.addWidget(browse_btn)
        layout.addLayout(dir_row)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel Export")
        cancel_btn.setObjectName("DangerButton")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        export_btn = QPushButton("Export")
        export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(export_btn)
        layout.addSpacing(6)
        layout.addLayout(btn_row)

        self._stem_opacity = QGraphicsOpacityEffect(self.stem_row_widget)
        self._stem_opacity.setOpacity(0.0)
        self.stem_row_widget.setGraphicsEffect(self._stem_opacity)
        self._stem_fade_anim = QPropertyAnimation(self._stem_opacity, b"opacity", self)
        self._stem_fade_anim.setDuration(180)
        self._stem_fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._stem_delay_timer = QTimer(self)
        self._stem_delay_timer.setSingleShot(True)
        self._stem_delay_timer.setInterval(100)
        self._stem_delay_timer.timeout.connect(self._run_stem_fade)
        self._stem_target_opacity = 0.0

        self.setWindowOpacity(0.0)
        self._dialog_fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._dialog_fade_anim.setDuration(200)
        self._dialog_fade_anim.setStartValue(0.0)
        self._dialog_fade_anim.setEndValue(1.0)
        self._dialog_fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._select_mode("all", immediate=True)

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        self.setWindowOpacity(0.0)
        QTimer.singleShot(100, self._dialog_fade_anim.start)

    def _run_stem_fade(self) -> None:
        self._stem_fade_anim.stop()
        self._stem_fade_anim.setStartValue(self._stem_opacity.opacity())
        self._stem_fade_anim.setEndValue(self._stem_target_opacity)
        self._stem_fade_anim.start()

    def _select_mode(self, mode: str, immediate: bool = False) -> None:
        self._mode = mode
        for key, (card, dot) in self._mode_cards.items():
            if key == mode:
                card.setStyleSheet(
                    "QFrame#ModeCard { background-color: #1c2233; border: 1px solid #6c8cff; }"
                )
                dot.setStyleSheet(
                    "background-color: #6c8cff; border: none; border-radius: 6px;"
                )
            else:
                card.setStyleSheet(
                    "QFrame#ModeCard { background-color: #181c23; border: 1px solid transparent; }"
                )
                dot.setStyleSheet(
                    "background-color: transparent; border: 2px solid #4b5563; border-radius: 6px;"
                )

        self._stem_delay_timer.stop()
        self._stem_fade_anim.stop()
        self._stem_target_opacity = 1.0 if mode == "single" else 0.0
        self.stem_row_widget.setVisible(True)
        self.stem_combo.setEnabled(mode == "single")
        if immediate:
            self._stem_opacity.setOpacity(self._stem_target_opacity)
        else:
            self._stem_delay_timer.start()

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Export Folder", self.dir_edit.text())
        if chosen:
            self.dir_edit.setText(chosen)

    def get_options(self) -> tuple[str, Optional[str], str, str]:
        """Return (mode, stem_name_or_none, format_key, output_dir)."""
        stem = self.stem_combo.currentData() if self._mode == "single" else None
        return self._mode, stem, self.format_combo.currentData(), self.dir_edit.text().strip()


class ExportConflictDialog(QDialog):
    """Frameless dark dialog asking whether to replace existing export file(s) or rename."""

    def __init__(
        self,
        existing_names: list[str],
        suggested_name: str,
        is_multi: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setFixedWidth(480)
        self.action: str = "cancel"  # "replace" | "rename" | "cancel"
        self.setStyleSheet(
            "QDialog { background-color: #0f1217; color: #e8ecf2; border: 1px solid #262c36; } "
            "QLabel { background: transparent; color: #e8ecf2; } "
            "QLineEdit { background-color: #181c23; border: 1px solid #303846; padding: 8px 12px; color: #e8ecf2; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        title = QLabel("File already exists")
        title.setStyleSheet("font-size: 17px; font-weight: 700; color: #eef1f6;")
        layout.addWidget(title)

        preview = ", ".join(existing_names[:4])
        if len(existing_names) > 4:
            preview += f" (+{len(existing_names) - 4} more)"
        desc_text = (
            f"Already found in this folder:\n{preview}\n\n"
            + (
                "Replace them or enter a new folder/name:"
                if is_multi
                else "Replace it or enter a different name:"
            )
        )
        desc = QLabel(desc_text)
        desc.setTextFormat(Qt.TextFormat.PlainText)
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 13px; color: #94a3b8;")
        layout.addWidget(desc)

        self.name_edit = QLineEdit(suggested_name)
        self.name_edit.selectAll()
        layout.addWidget(self.name_edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self._on_cancel)

        replace_btn = QPushButton("Replace")
        replace_btn.setObjectName("DangerButton")
        replace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        replace_btn.clicked.connect(self._on_replace)

        rename_btn = QPushButton("Save with New Name")
        rename_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        rename_btn.clicked.connect(self._on_rename)

        btn_row.addWidget(cancel_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(replace_btn)
        btn_row.addWidget(rename_btn)
        layout.addSpacing(4)
        layout.addLayout(btn_row)

    def _on_cancel(self) -> None:
        self.action = "cancel"
        self.reject()

    def _on_replace(self) -> None:
        self.action = "replace"
        self.accept()

    def _on_rename(self) -> None:
        self.action = "rename"
        self.accept()

    def get_result(self) -> tuple[str, str]:
        """Return `(action, entered_name)`."""
        return self.action, self.name_edit.text().strip()


class ChordCloudPanel(QFrame):
    """Floating dark cloud panel displaying all chords in a 4-column grid with live highlight."""

    _ACTIVE_STYLE = (
        "background-color: #6c8cff; color: #0b0d12; font-weight: 700; "
        "font-size: 14px; padding: 8px 14px; border: none;"
    )
    _INACTIVE_STYLE = (
        "background-color: #1b2029; color: #cbd5e1; font-weight: 500; "
        "font-size: 14px; padding: 8px 14px; border: none;"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet(
            "ChordCloudPanel { background-color: #14181e; border: 1px solid #262c36; }"
        )
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 14)
        self._layout.setHorizontalSpacing(10)
        self._layout.setVerticalSpacing(10)
        self._chip_pool: list[QLabel] = []
        self._chips: dict[str, QLabel] = {}
        self._empty_label = QLabel("No chords detected yet.")
        self._empty_label.setStyleSheet("color: #8c96a6; font-size: 13px; background: transparent;")
        self._empty_label.setVisible(False)
        self._layout.addWidget(self._empty_label, 0, 0)
        self._active_chord = ""
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(180)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        self.setWindowOpacity(0.0)
        QTimer.singleShot(100, self._fade_anim.start)

    def set_chords(self, chords: list[str], active_chord: str = "") -> None:
        unique: list[str] = []
        seen: set[str] = set()
        for ch in chords:
            if ch not in seen:
                seen.add(ch)
                unique.append(ch)

        self._chips.clear()
        if not unique:
            for lbl in self._chip_pool:
                lbl.setVisible(False)
            self._empty_label.setVisible(True)
            self._active_chord = ""
            return

        self._empty_label.setVisible(False)
        cols = 4
        while len(self._chip_pool) < len(unique):
            lbl = QLabel()
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(72, 38)
            lbl.setStyleSheet(self._INACTIVE_STYLE)
            self._chip_pool.append(lbl)

        for idx, chord in enumerate(unique):
            lbl = self._chip_pool[idx]
            lbl.setText(chord)
            self._layout.addWidget(lbl, idx // cols, idx % cols)
            lbl.setVisible(True)
            self._chips[chord] = lbl

        for idx in range(len(unique), len(self._chip_pool)):
            self._chip_pool[idx].setVisible(False)

        self._active_chord = ""
        self.set_active_chord(active_chord)

    def set_active_chord(self, active_chord: str) -> None:
        prev = self._active_chord
        if prev == active_chord:
            return
        self._active_chord = active_chord
        if prev in self._chips:
            self._chips[prev].setStyleSheet(self._INACTIVE_STYLE)
        if active_chord in self._chips:
            self._chips[active_chord].setStyleSheet(self._ACTIVE_STYLE)
        elif not prev:
            for chord, lbl in self._chips.items():
                lbl.setStyleSheet(self._ACTIVE_STYLE if chord == active_chord else self._INACTIVE_STYLE)


class ScatteredIconsBackground(QWidget):
    """Subtle wallpaper of scattered, rotated stem icons behind the main canvas."""

    def __init__(self, seed: int = 7, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._seed = seed
        self._items = self._generate_items(seed)
        self._cache: QPixmap | None = None
        self._cache_key: tuple[int, int, float] = (0, 0, 0.0)

    @staticmethod
    def _generate_items(seed: int) -> list[tuple[str, str, float, float, int, float, float]]:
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

    def _ensure_cache(self) -> None:
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return
        dpr = float(self.devicePixelRatioF())
        key = (w, h, dpr)
        if self._cache is not None and self._cache_key == key:
            return

        self._cache_key = key
        pix = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        wf = float(w)
        hf = float(h)
        for name, color, xr, yr, size, angle, opacity in self._items:
            icon_pix = make_stem_pixmap(name, color, size)
            painter.save()
            painter.setOpacity(opacity)
            painter.translate(xr * wf, yr * hf)
            painter.rotate(angle)
            painter.drawPixmap(-size // 2, -size // 2, icon_pix)
            painter.restore()
        painter.end()
        self._cache = pix

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, event: object) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        self._ensure_cache()
        if self._cache is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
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
        self._inactive_color = QColor("#252b36")
        self._gradient: QLinearGradient | None = None
        self._gradient_width = -1.0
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

        if self._gradient is None or abs(self._gradient_width - w) > 0.5:
            self._gradient_width = w
            grad = QLinearGradient(0.0, 0.0, w, 0.0)
            grad.setColorAt(0.0, QColor("#6c8cff"))
            grad.setColorAt(0.55, QColor("#a78bfa"))
            grad.setColorAt(1.0, QColor("#f472b6"))
            self._gradient = grad

        gradient = self._gradient
        inactive_color = self._inactive_color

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


class ToastNotification(QFrame):
    """Floating bottom-right dark cloud toast notification with auto-dismiss."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setVisible(False)
        self.setMinimumWidth(400)
        self.setMaximumWidth(560)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            "ToastNotification { background-color: #14181e; border: 1px solid #303846; } "
            "QLabel { background: transparent; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(8)

        self.title_label = QLabel("")
        self.title_label.setStyleSheet("font-size: 16px; font-weight: 700; color: #3ddc97;")
        self.body_label = QLabel("")
        self.body_label.setTextFormat(Qt.TextFormat.PlainText)
        self.body_label.setWordWrap(True)
        self.body_label.setStyleSheet("font-size: 13px; color: #e2e8f0;")

        layout.addWidget(self.title_label)
        layout.addWidget(self.body_label)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)
        self._opacity = QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(0.0)
        self.setGraphicsEffect(self._opacity)
        self._fade_anim = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade_anim.setDuration(220)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def show_message(self, title: str, body: str, timeout_ms: int = 6000) -> None:
        self.title_label.setText(title)
        self.body_label.setText(body)
        self.adjustSize()
        self.reposition()
        self._opacity.setOpacity(0.0)
        self.show()
        self.raise_()
        QTimer.singleShot(100, self._fade_anim.start)
        self._hide_timer.start(timeout_ms)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        margin = 20
        x = max(margin, parent.width() - self.width() - margin)
        y = max(margin, parent.height() - self.height() - margin)
        self.move(x, y)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._hide_timer.stop()
        self.hide()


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

        layout.addWidget(self.title_label)
        layout.addSpacing(6)
        layout.addWidget(self.waveform_progress)
        layout.addWidget(self.percent_label)
        layout.addWidget(self.message_label)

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
        layout.setContentsMargins(20, 12, 20, 12)
        layout.setSpacing(0)

        self.icon_widget = _UploadIconWidget()
        layout.addWidget(self.icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        self.title_label = QLabel("Drop your audio file")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(
            "font-size: 22px; font-weight: 600; color: #eef1f6; background: transparent; margin-top: -56px;"
        )

        layout.addWidget(self.title_label, alignment=Qt.AlignmentFlag.AlignCenter)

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
