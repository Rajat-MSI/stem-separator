"""Always-dark minimalistic PySide6 main window (SRS FR-5.1, FR-1.3, FR-2.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from stem_separator.audio.ingestion import AudioIngestionError, ingest_audio
from stem_separator.audio.mixer import AudioPlayer, MultiTrackMixer
from stem_separator.config import APP_NAME, AppConfig
from stem_separator.core.hardware import ComputeDevice, detect_compute_device
from stem_separator.core.separator import (
    SeparationCancelledError,
    SeparationProgress,
    SeparationResult,
    StemSeparator,
)
from stem_separator.models.presets import DEFAULT_PRESET_KEY, PRESETS
from stem_separator.ui.theme import DARK_QSS
from stem_separator.ui.widgets import (
    DropZoneWidget,
    GlowArtWidget,
    ProcessingWidget,
    ScatteredIconsBackground,
    StemStripWidget,
    compute_waveform_peaks,
    create_app_icon,
    make_ui_icon,
)


def _format_time(seconds: float) -> str:
    secs = max(0, int(seconds))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _extract_album_art(media_path: Path, size: int = 36) -> QPixmap:
    """Extract embedded cover art via FFmpeg, or fall back to the app waveform badge."""
    import subprocess
    import tempfile

    from stem_separator.audio.ingestion import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(media_path), "-an", "-vcodec", "copy", str(tmp_path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                pix = QPixmap(str(tmp_path))
                if not pix.isNull():
                    return pix.scaled(
                        size,
                        size,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
        except Exception:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)

    return create_app_icon().pixmap(size, size)


def _extract_track_metadata(media_path: Path) -> tuple[str, str]:
    """Return (display_title, subtitle_line) using FFmpeg tags if available."""
    import re
    import subprocess

    from stem_separator.audio.ingestion import find_ffmpeg

    title = media_path.stem
    artist = ""
    album = ""

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, "-i", str(media_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            info = proc.stderr or ""
            for key in ("title", "artist", "album"):
                match = re.search(rf"^\s*{key}\s*:\s*(.+)$", info, flags=re.IGNORECASE | re.MULTILINE)
                if match:
                    val = match.group(1).strip()
                    if key == "title" and val:
                        title = val
                    elif key == "artist" and val:
                        artist = val
                    elif key == "album" and val:
                        album = val
        except Exception:
            pass

    parts = [p for p in (artist, album) if p]
    return title, " • ".join(parts)


class SeparationWorker(QThread):
    """Background worker thread running ingestion + AI separation without freezing UI."""

    progress = Signal(object)  # SeparationProgress
    finished_ok = Signal(object)  # SeparationResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        source_path: Path,
        preset_key: str,
        config: AppConfig,
        device: ComputeDevice,
    ) -> None:
        super().__init__()
        self.source_path = source_path
        self.preset_key = preset_key
        self.config = config
        self.device = device
        self.separator = StemSeparator(config=config, device=device)

    def cancel(self) -> None:
        self.separator.cancel()

    def run(self) -> None:
        try:
            self.progress.emit(
                SeparationProgress(0.0, 0.0, None, "Validating and normalizing audio...")
            )
            track = ingest_audio(self.source_path, config=self.config)
            result = self.separator.separate(
                track.cached_wav_path,
                preset_key=self.preset_key,
                on_progress=lambda p: self.progress.emit(p),
            )
            self.finished_ok.emit(result)
        except SeparationCancelledError:
            self.cancelled.emit()
        except (AudioIngestionError, Exception) as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main desktop shell for the offline AI stem separation platform."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.device = detect_compute_device()
        self.mixer = MultiTrackMixer(sample_rate=self.config.sample_rate)
        self.player = AudioPlayer(self.mixer)
        self._selected_file: Optional[Path] = None
        self._worker: Optional[SeparationWorker] = None
        self._stem_strips: list[StemStripWidget] = []
        self._seeking = False

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(create_app_icon())
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1180, 760)
        self.setMinimumSize(920, 620)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._update_transport_ui)
        self._timer.start()

    def _build_ui(self) -> None:
        self.stack = QStackedWidget()

        # --- Page 0: Minimal Landing / Drop Screen ---
        landing_page = QWidget()
        self.landing_bg = ScatteredIconsBackground(seed=11, parent=landing_page)
        landing_layout = QVBoxLayout(landing_page)
        landing_layout.setContentsMargins(48, 48, 48, 48)
        landing_layout.addStretch(1)

        self.drop_zone = DropZoneWidget()
        self.drop_zone.file_dropped.connect(self._on_file_selected)
        self.drop_zone.browse_clicked.connect(self._on_browse_clicked)
        landing_layout.addWidget(self.drop_zone, alignment=Qt.AlignmentFlag.AlignCenter)
        landing_layout.addStretch(1)

        self.stack.addWidget(landing_page)

        # --- Page 1: Studio Player & Stem Separator Workspace ---
        workspace = QWidget()
        self.workspace_bg = ScatteredIconsBackground(seed=29, parent=workspace)
        main_layout = QVBoxLayout(workspace)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header bar (used on the pre-separation screen)
        self.header = QFrame()
        self.header.setObjectName("HeaderBar")
        h_layout = QHBoxLayout(self.header)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(10)

        self.back_btn = QPushButton("New Track")
        self.back_btn.clicked.connect(self._on_new_track)

        h_layout.addStretch(1)
        h_layout.addWidget(self.back_btn)
        main_layout.addWidget(self.header)

        # Mixer track header (above player: album art + title + metadata + New Track on right)
        self.mixer_header = QFrame()
        self.mixer_header.setObjectName("HeaderBar")
        self.mixer_header.setVisible(False)
        mh_layout = QHBoxLayout(self.mixer_header)
        mh_layout.setContentsMargins(4, 2, 4, 6)
        mh_layout.setSpacing(14)

        self.mixer_art_label = QLabel()
        self.mixer_art_label.setFixedSize(68, 68)
        self.mixer_art_label.setStyleSheet("background: transparent;")

        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(0, 0, 0, 0)
        meta_col.setSpacing(4)

        self.mixer_title_label = QLabel("")
        self.mixer_title_label.setStyleSheet(
            "font-size: 22px; font-weight: 600; color: #eef1f6; background: transparent;"
        )
        self.mixer_meta_label = QLabel("")
        self.mixer_meta_label.setStyleSheet(
            "font-size: 13px; color: #8c96a6; background: transparent;"
        )
        meta_col.addWidget(self.mixer_title_label)
        meta_col.addWidget(self.mixer_meta_label)

        self.mixer_new_track_btn = QPushButton("New Track")
        self.mixer_new_track_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mixer_new_track_btn.clicked.connect(self._on_new_track)

        mh_layout.addWidget(self.mixer_art_label)
        mh_layout.addLayout(meta_col, stretch=1)
        mh_layout.addWidget(self.mixer_new_track_btn)
        main_layout.addWidget(self.mixer_header)

        # Pre-separation hero card (fills the frame before stems are separated)
        self.ready_card = QFrame()
        self.ready_card.setObjectName("Card")
        ready_layout = QVBoxLayout(self.ready_card)
        ready_layout.setContentsMargins(40, 24, 40, 36)
        ready_layout.setSpacing(14)
        ready_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.hero_art_widget = GlowArtWidget(art_size=148)

        self.hero_title_label = QLabel("")
        self.hero_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hero_title_label.setStyleSheet(
            "font-size: 18px; font-weight: 600; color: #eef1f6; background: transparent;"
        )

        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)
        controls_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumHeight(50)
        self.preset_combo.setMinimumWidth(340)
        self.preset_combo.setStyleSheet("font-size: 14px; padding: 8px 14px;")
        for key, preset in PRESETS.items():
            self.preset_combo.addItem(preset.label, userData=key)
        default_idx = list(PRESETS.keys()).index(DEFAULT_PRESET_KEY)
        self.preset_combo.setCurrentIndex(default_idx)

        self.hero_separate_btn = QPushButton("Separate Stems")
        self.hero_separate_btn.setObjectName("PrimaryButton")
        self.hero_separate_btn.setFixedSize(200, 50)
        self.hero_separate_btn.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.hero_separate_btn.clicked.connect(self._on_separate_clicked)

        controls_row.addWidget(self.preset_combo)
        controls_row.addWidget(self.hero_separate_btn)

        ready_layout.addWidget(self.hero_art_widget, alignment=Qt.AlignmentFlag.AlignCenter)
        ready_layout.addWidget(self.hero_title_label)
        ready_layout.addSpacing(8)
        ready_layout.addLayout(controls_row)
        main_layout.addWidget(self.ready_card, stretch=1)

        # Action / progress row (visible while separating)
        action_row = QHBoxLayout()
        self.separate_btn = QPushButton("Separate Stems")
        self.separate_btn.setObjectName("PrimaryButton")
        self.separate_btn.setEnabled(False)
        self.separate_btn.setVisible(False)
        self.separate_btn.clicked.connect(self._on_separate_clicked)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

        action_row.addWidget(self.separate_btn)
        action_row.addWidget(self.cancel_btn)
        action_row.addWidget(self.progress_bar, stretch=1)
        main_layout.addLayout(action_row)

        self.status_label = QLabel("")
        self.status_label.setObjectName("Muted")
        self.status_label.setVisible(False)
        main_layout.addWidget(self.status_label)

        # Animated processing card (shown while separating, hides raw logs)
        self.processing_card = ProcessingWidget()
        self.processing_card.setVisible(False)
        self.processing_card.cancel_clicked.connect(self._on_cancel_clicked)
        main_layout.addWidget(self.processing_card, stretch=1)

        # Transport bar (above stems, below New Track header)
        self.transport_bar = QFrame()
        self.transport_bar.setObjectName("TransportBar")
        self.transport_bar.setVisible(False)
        t_layout = QHBoxLayout(self.transport_bar)
        t_layout.setContentsMargins(14, 10, 14, 10)
        t_layout.setSpacing(10)

        self._play_icon = make_ui_icon("play", "#e8ecf2", 18)
        self._pause_icon = make_ui_icon("pause", "#e8ecf2", 18)
        self._stop_icon = make_ui_icon("stop", "#e8ecf2", 16)

        self.play_btn = QPushButton()
        self.play_btn.setIcon(self._play_icon)
        self.play_btn.setIconSize(QSize(18, 18))
        self.play_btn.setFixedSize(46, 36)
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._on_play_pause)

        self.stop_btn = QPushButton()
        self.stop_btn.setIcon(self._stop_icon)
        self.stop_btn.setIconSize(QSize(16, 16))
        self.stop_btn.setFixedSize(46, 36)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setObjectName("Muted")
        self.time_label.setFixedWidth(96)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 1000)
        self.seek_slider.setEnabled(False)
        self.seek_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.seek_slider.sliderReleased.connect(self._on_seek_released)

        t_layout.addWidget(self.play_btn)
        t_layout.addWidget(self.stop_btn)
        t_layout.addWidget(self.time_label)
        t_layout.addWidget(self.seek_slider, stretch=1)
        main_layout.addWidget(self.transport_bar)

        # Stems scroll area
        self.stems_scroll = QScrollArea()
        self.stems_scroll.setWidgetResizable(True)
        self.stems_scroll.setVisible(False)
        self.stems_container = QWidget()
        self.stems_layout = QVBoxLayout(self.stems_container)
        self.stems_layout.setContentsMargins(0, 4, 0, 0)
        self.stems_layout.setSpacing(6)
        self.stems_scroll.setWidget(self.stems_container)
        main_layout.addWidget(self.stems_scroll, stretch=1)

        self.stack.addWidget(workspace)
        self.stack.setCurrentIndex(0)
        self.setCentralWidget(self.stack)

        # Ensure every button and dropdown uses a pointer cursor
        for widget in (*self.findChildren(QPushButton), *self.findChildren(QComboBox)):
            widget.setCursor(Qt.CursorShape.PointingHandCursor)

    def _sync_background_geometry(self) -> None:
        if not hasattr(self, "stack"):
            return
        full_rect = self.stack.rect()
        if hasattr(self, "landing_bg"):
            self.landing_bg.setGeometry(full_rect)
            self.landing_bg.lower()
        if hasattr(self, "workspace_bg"):
            self.workspace_bg.setGeometry(full_rect)
            self.workspace_bg.lower()

    def _switch_to_page(self, index: int) -> None:
        """Switch stacked pages with a smooth opacity fade-in animation."""
        self.stack.setCurrentIndex(index)
        self._sync_background_geometry()
        page = self.stack.currentWidget()
        if page is None:
            return
        effect = QGraphicsOpacityEffect(page)
        page.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(260)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(lambda: page.setGraphicsEffect(None))
        self._page_anim = anim
        anim.start()

    def _on_new_track(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.player.stop()
        self.mixer.clear()
        self._clear_stem_strips()
        self._selected_file = None
        self.play_btn.setEnabled(False)
        self.play_btn.setText("Play")
        self.stop_btn.setEnabled(False)
        self.seek_slider.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.mixer_header.setVisible(False)
        self.transport_bar.setVisible(False)
        self._switch_to_page(0)

    def _on_browse_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio or Video File",
            "",
            "Media Files (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.wma *.aiff *.aif *.opus *.mp4 *.mkv *.mov);;All Files (*)",
        )
        if file_path:
            self._on_file_selected(file_path)

    def _on_file_selected(self, file_path: str) -> None:
        self._selected_file = Path(file_path)
        self.hero_art_widget.set_pixmap(_extract_album_art(self._selected_file, size=148))
        self.hero_title_label.setText(self._selected_file.name)
        self.ready_card.setVisible(True)
        self.header.setVisible(True)
        self.mixer_header.setVisible(False)
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.stems_scroll.setVisible(False)
        self.separate_btn.setEnabled(True)
        self.separate_btn.setVisible(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.status_label.setVisible(False)
        self.transport_bar.setVisible(False)
        self._switch_to_page(1)

    def _on_separate_clicked(self) -> None:
        if not self._selected_file:
            return
        preset_key = self.preset_combo.currentData()
        self.ready_card.setVisible(False)
        self.back_btn.setVisible(False)
        self.mixer_header.setVisible(False)
        self.stems_scroll.setVisible(False)
        self.processing_card.setVisible(True)
        self.processing_card.start()
        self.separate_btn.setEnabled(False)
        self.separate_btn.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.status_label.setVisible(False)
        self.transport_bar.setVisible(False)

        self._worker = SeparationWorker(
            source_path=self._selected_file,
            preset_key=preset_key,
            config=self.config,
            device=self.device,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_separation_done)
        self._worker.failed.connect(self._on_separation_failed)
        self._worker.cancelled.connect(self._on_separation_cancelled)
        self._worker.start()

    def _on_cancel_clicked(self) -> None:
        if self._worker:
            self.processing_card.cancel_btn.setEnabled(False)
            self.processing_card.message_label.setText("Cancelling...")
            self._worker.cancel()

    def _on_progress(self, progress: SeparationProgress) -> None:
        self.progress_bar.setValue(int(progress.percent))
        self.processing_card.update_from_backend(progress.percent, progress.message)

    def _on_separation_done(self, result: SeparationResult) -> None:
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.header.setVisible(False)
        self.back_btn.setVisible(False)
        if self._selected_file is not None:
            self.mixer_art_label.setPixmap(_extract_album_art(self._selected_file, size=68))
            title, meta = _extract_track_metadata(self._selected_file)
            self.mixer_title_label.setText(title)
            self.mixer_meta_label.setText(meta or self._selected_file.name)
        self.mixer_header.setVisible(True)
        self.stems_scroll.setVisible(True)
        self.transport_bar.setVisible(True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.separate_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setVisible(False)
        self._load_stems_into_mixer(result.stems)

    def _on_separation_failed(self, message: str) -> None:
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.back_btn.setVisible(True)
        self.ready_card.setVisible(True)
        self.header.setVisible(True)
        self.mixer_header.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.transport_bar.setVisible(False)
        self.separate_btn.setEnabled(True)
        QMessageBox.critical(self, "Error", message)

    def _on_separation_cancelled(self) -> None:
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.back_btn.setVisible(True)
        self.ready_card.setVisible(True)
        self.header.setVisible(True)
        self.mixer_header.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.transport_bar.setVisible(False)
        self.separate_btn.setEnabled(True)
        self.progress_bar.setValue(0)

    def _clear_stem_strips(self) -> None:
        self._stem_strips.clear()
        while self.stems_layout.count() > 1:
            item = self.stems_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _load_preview_mixer(self, preset_key: str = "6-stem") -> None:
        """Populate the mixer UI directly with mock waveforms for instant UI preview."""
        import numpy as np

        self.player.stop()
        self.mixer.clear()
        self._clear_stem_strips()
        self.ready_card.setVisible(False)
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.progress_bar.setVisible(False)
        self.status_label.setVisible(False)
        self.header.setVisible(False)
        self.back_btn.setVisible(False)
        self.mixer_art_label.setPixmap(create_app_icon().pixmap(68, 68))
        self.mixer_title_label.setText("Midnight Echoes")
        self.mixer_meta_label.setText("Sample Artist • Studio Session • 04:18")
        self.mixer_header.setVisible(True)
        self.stems_scroll.setVisible(True)
        self.transport_bar.setVisible(True)

        preset = PRESETS.get(preset_key, PRESETS[DEFAULT_PRESET_KEY])
        rng = np.random.default_rng(42)
        for idx, stem_name in enumerate(preset.stems):
            x = np.linspace(0.0, 12.0, 160)
            peaks = np.abs(np.sin(x + idx * 0.9)) * rng.uniform(0.35, 1.0, size=160)
            peaks = peaks.astype(np.float32)

            strip = StemStripWidget(stem_name)
            strip.set_waveform_peaks(peaks)
            strip.set_playhead_progress(0.28)
            self._stem_strips.append(strip)
            self.stems_layout.insertWidget(self.stems_layout.count() - 1, strip)

        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.seek_slider.setEnabled(True)
        self.seek_slider.setValue(280)
        self.time_label.setText("01:12 / 04:18")
        self.stack.setCurrentIndex(1)

    def _load_stems_into_mixer(self, stems: dict[str, Path]) -> None:
        import soundfile as sf  # type: ignore[import-untyped]

        self.player.stop()
        self.mixer.clear()
        self._clear_stem_strips()

        for stem_name, stem_path in stems.items():
            data, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
            if sr == self.mixer.sample_rate:
                self.mixer.load_stem(stem_name, data)
            else:
                self.mixer.load_stem_file(stem_name, stem_path)

            strip = StemStripWidget(stem_name)
            strip.set_waveform_peaks(compute_waveform_peaks(data, num_bins=160))
            strip.volume_changed.connect(self.mixer.set_volume)
            strip.mute_toggled.connect(self.mixer.set_mute)
            strip.solo_toggled.connect(self.mixer.set_solo)
            strip.pan_changed.connect(self.mixer.set_pan)
            strip.seek_requested.connect(self._on_waveform_seek)
            self._stem_strips.append(strip)
            self.stems_layout.insertWidget(self.stems_layout.count() - 1, strip)

        has_audio = self.mixer.num_frames > 0
        self.play_btn.setEnabled(has_audio)
        self.stop_btn.setEnabled(has_audio)
        self.seek_slider.setEnabled(has_audio)
        self._update_transport_ui()

    def _on_waveform_seek(self, ratio: float) -> None:
        duration = self.mixer.duration_seconds
        if duration > 0:
            self.player.seek(ratio * duration)
            self._update_transport_ui()

    def _on_play_pause(self) -> None:
        if self.player.is_playing:
            self.player.pause()
            self.play_btn.setIcon(self._play_icon)
        else:
            self.player.play()
            self.play_btn.setIcon(self._pause_icon)

    def _on_stop(self) -> None:
        self.player.stop()
        self.play_btn.setIcon(self._play_icon)
        self._update_transport_ui()

    def _on_seek_released(self) -> None:
        self._seeking = False
        duration = self.mixer.duration_seconds
        if duration > 0:
            self.player.seek((self.seek_slider.value() / 1000.0) * duration)

    def _update_transport_ui(self) -> None:
        duration = self.mixer.duration_seconds
        pos = self.player.position_seconds
        self.time_label.setText(f"{_format_time(pos)} / {_format_time(duration)}")
        if not self._seeking and duration > 0:
            ratio = pos / duration
            self.seek_slider.setValue(int(ratio * 1000))
            for strip in self._stem_strips:
                strip.set_playhead_progress(ratio)
        if not self.player.is_playing:
            self.play_btn.setIcon(self._play_icon)

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        self._sync_background_geometry()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._sync_background_geometry()

    def closeEvent(self, event: object) -> None:
        self.player.stop()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        super().closeEvent(event)  # type: ignore[arg-type]
