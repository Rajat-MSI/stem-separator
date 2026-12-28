"""Always-dark minimalistic PySide6 main window (SRS FR-5.1, FR-1.3, FR-2.4)."""

from __future__ import annotations

import re
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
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

from stem_separator.audio.exporter import (
    EXPORT_FORMATS,
    ExportError,
    export_all_stems,
    export_audio_array,
    export_mixer_streaming,
    resolve_safe_child_path,
    sanitize_filename_component,
)
from stem_separator.audio.ingestion import (
    AudioIngestionError,
    FFPROBE_TIMEOUT_SECONDS,
    _ensure_stereo_and_resample,
    find_ffmpeg,
    ingest_audio,
    subprocess_no_window_kwargs,
    validate_safe_media_path,
)
from stem_separator.audio.mixer import AudioPlayer, MultiTrackMixer
from stem_separator.audio.practice import (
    transpose_chord_label,
    transpose_key_label,
)
from stem_separator.config import APP_NAME, AppConfig
from stem_separator.core.extras import ChordSegment, analyze_track_features
from stem_separator.core.hardware import ComputeDevice, detect_compute_device
from stem_separator.core.separator import (
    SeparationCancelledError,
    SeparationProgress,
    SeparationResult,
    StemSeparator,
)
from stem_separator.models.presets import DEFAULT_PRESET_KEY, PRESETS
from stem_separator.storage.library import ProjectLibrary
from stem_separator.ui.theme import DARK_QSS
from stem_separator.ui.widgets import (
    ChordCloudPanel,
    DropZoneWidget,
    ExportConflictDialog,
    ExportDialog,
    GlowArtWidget,
    LibraryPanel,
    ProcessingWidget,
    ScatteredIconsBackground,
    StemStripWidget,
    ToastNotification,
    compute_waveform_peaks,
    create_app_icon,
    make_ui_icon,
)


STEM_DISPLAY_ORDER: tuple[str, ...] = (
    "vocals",
    "drums",
    "bass",
    "guitar",
    "piano",
    "other",
    "no_vocals",
)


def _sort_stem_names(names: object) -> list[str]:
    """Order stems in real-world mixing priority with Vocals always on top."""
    order = {name: idx for idx, name in enumerate(STEM_DISPLAY_ORDER)}
    return sorted(names, key=lambda s: (order.get(str(s).lower(), len(order)), str(s).lower()))  # type: ignore[arg-type]


def _log_analysis_error(config: AppConfig) -> None:
    """Append the current exception traceback to analysis_error.log for diagnostics."""
    import traceback

    try:
        config.ensure_directories()
        log_path = config.data_dir / "analysis_error.log"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())
            fh.write("\n" + ("-" * 60) + "\n")
    except Exception:
        pass


def _format_time(seconds: float) -> str:
    secs = max(0, int(seconds))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _extract_album_art_bytes(media_path: Path) -> Optional[bytes]:
    """Extract embedded cover art bytes via FFmpeg (thread-safe; no QPixmap created)."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        safe_in = validate_safe_media_path(media_path)
        safe_out = validate_safe_media_path(tmp_path)
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                safe_in,
                "-an",
                "-vcodec",
                "copy",
                safe_out,
            ],
            capture_output=True,
            timeout=FFPROBE_TIMEOUT_SECONDS,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            return tmp_path.read_bytes()
    except Exception:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)
    return None


def _bytes_to_pixmap(raw: Optional[bytes], size: int) -> QPixmap:
    """Convert raw cover-art image bytes to a scaled QPixmap on the GUI thread."""
    if raw:
        pix = QPixmap()
        if pix.loadFromData(raw) and not pix.isNull():
            return pix.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
    return create_app_icon().pixmap(size, size)


def _extract_album_art(media_path: Path, size: int = 36) -> QPixmap:
    """Extract embedded cover art via FFmpeg, or fall back to the app waveform badge."""
    return _bytes_to_pixmap(_extract_album_art_bytes(media_path), size)


def _extract_track_metadata(media_path: Path) -> tuple[str, str]:
    """Return (display_title, subtitle_line) using FFmpeg tags if available."""
    title = media_path.stem
    artist = ""
    album = ""

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        try:
            safe_in = validate_safe_media_path(media_path)
            proc = subprocess.run(
                [ffmpeg, "-protocol_whitelist", "file,pipe", "-i", safe_in],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=FFPROBE_TIMEOUT_SECONDS,
                check=False,
                **subprocess_no_window_kwargs(),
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
    device_detected = Signal(object)  # ComputeDevice

    def __init__(
        self,
        source_path: Path,
        preset_key: str,
        config: AppConfig,
        device: Optional[ComputeDevice] = None,
    ) -> None:
        super().__init__()
        self.source_path = source_path
        self.preset_key = preset_key
        self.config = config
        self.device = device
        self.separator: Optional[StemSeparator] = None

    def cancel(self) -> None:
        if self.separator is not None:
            self.separator.cancel()

    def run(self) -> None:
        try:
            self.progress.emit(
                SeparationProgress(0.0, 0.0, None, "Validating and normalizing audio...")
            )
            if self.device is None:
                from stem_separator.models.presets import find_onnx_model, get_preset

                preset = get_preset(self.preset_key)
                has_onnx = (
                    find_onnx_model(
                        preset.model_name,
                        self.config.models_dir,
                        bundled_models_dir=self.config.bundled_models_dir,
                    )
                    is not None
                )
                self.device = detect_compute_device(prefer_directml=has_onnx)
                self.device_detected.emit(self.device)
            self.separator = StemSeparator(config=self.config, device=self.device)
            track = ingest_audio(self.source_path, config=self.config)
            result = self.separator.separate(
                track.cached_wav_path,
                preset_key=self.preset_key,
                on_progress=lambda p: self.progress.emit(p),
            )
            # Detect BPM, key, and chords in a single librosa pass during processing
            bpm: Optional[float] = None
            key: Optional[str] = None
            chords: list[ChordSegment] = []
            try:
                self.progress.emit(
                    SeparationProgress(96.0, result.elapsed_seconds, None, "Analyzing tempo, key, and chords...")
                )
                bpm, key, chords = analyze_track_features(track.cached_wav_path)
            except Exception:
                _log_analysis_error(self.config)
            self.finished_ok.emit((result, track.cached_wav_path, bpm, key, chords))
        except SeparationCancelledError:
            self.cancelled.emit()
        except (AudioIngestionError, Exception) as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main desktop shell for the offline AI stem separation platform."""

    _analysis_ready = Signal(object, object, object)
    _media_info_ready = Signal(int, object, str, str, str)
    _stems_ready = Signal(int, object, object)
    _export_done = Signal(str)
    _export_failed = Signal(str)

    _EXPORT_MESSAGES: tuple[str, ...] = (
        "Mixing down your studio master...",
        "Preserving crisp transients and clarity...",
        "Encoding high-fidelity audio...",
        "Polishing final output levels...",
        "Almost ready to save to disk...",
    )

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self._analysis_ready.connect(self._on_analysis_ready)
        self._media_info_ready.connect(self._on_media_info_ready)
        self._stems_ready.connect(self._on_stems_ready)
        self._export_done.connect(self._on_export_done)
        self._export_failed.connect(self._on_export_failed)
        self._current_stem_paths: dict[str, Path] = {}
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.library = ProjectLibrary(self.config.db_path)
        # Lazily resolved inside SeparationWorker so startup never loads torch/CUDA DLLs
        self.device: Optional[ComputeDevice] = None
        self._media_req_id = 0
        self._media_cache: OrderedDict[tuple[str, int, int], tuple[Optional[bytes], str, str]] = OrderedDict()
        self._stems_load_gen = 0
        self._exporting = False
        self._export_thread: Optional[threading.Thread] = None
        self._page_anim: Optional[QPropertyAnimation] = None
        self._last_time_text = ""
        self._last_slider_val = -1
        self._last_playhead_ratio = -1.0
        self.mixer = MultiTrackMixer(sample_rate=self.config.sample_rate)
        self.player = AudioPlayer(self.mixer)
        self._selected_file: Optional[Path] = None
        self._worker: Optional[SeparationWorker] = None
        self._stem_strips: list[StemStripWidget] = []
        self._seeking = False
        self._base_key: Optional[str] = None
        self._base_bpm: Optional[float] = None
        self._semitones: int = 0
        self._tempo_rate: float = 1.0
        self._chords: list[ChordSegment] = []
        self._chord_cloud_signature: tuple[object, ...] = ()
        self._last_active_chord: str = ""

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(create_app_icon())
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self._drag_pos: Optional[object] = None
        self.resize(1240, 840)
        self.setMinimumSize(960, 680)
        self.setAcceptDrops(True)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._update_transport_ui)

        self._export_msg_idx = 0
        self._export_pct = 35.0
        self._export_anim_timer = QTimer(self)
        self._export_anim_timer.setInterval(1200)
        self._export_anim_timer.timeout.connect(self._tick_export_anim)

    def _on_device_ready(self, dev: object) -> None:
        self.device = dev  # type: ignore[assignment]

    @staticmethod
    def _media_cache_key(media_path: Path) -> Optional[tuple[str, int, int]]:
        try:
            resolved = media_path.resolve()
            st = resolved.stat()
            return (str(resolved), int(st.st_size), int(st.st_mtime_ns))
        except Exception:
            return None

    def _request_media_info(self, media_path: Path, target: str) -> None:
        """Load album art + tags asynchronously with in-memory caching."""
        self._media_req_id += 1
        req_id = self._media_req_id
        cache_key = self._media_cache_key(media_path)
        if cache_key is not None and cache_key in self._media_cache:
            self._media_cache.move_to_end(cache_key)
            raw_art, title, meta = self._media_cache[cache_key]
            self._apply_media_info(raw_art, title, meta, target, media_path)
            return

        def _worker() -> None:
            raw_art = _extract_album_art_bytes(media_path)
            title, meta = _extract_track_metadata(media_path)
            if cache_key is not None:
                self._media_cache[cache_key] = (raw_art, title, meta)
                while len(self._media_cache) > 32:
                    self._media_cache.popitem(last=False)
            self._media_info_ready.emit(req_id, raw_art, title, meta, target)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_media_info_ready(
        self, req_id: int, raw_art: object, title: str, meta: str, target: str
    ) -> None:
        if req_id != self._media_req_id or self._selected_file is None:
            return
        self._apply_media_info(
            raw_art if isinstance(raw_art, (bytes, bytearray)) else None,
            title,
            meta,
            target,
            self._selected_file,
        )

    def _apply_media_info(
        self,
        raw_art: Optional[bytes],
        title: str,
        meta: str,
        target: str,
        media_path: Path,
    ) -> None:
        if target == "hero":
            self.hero_art_widget.set_pixmap(_bytes_to_pixmap(raw_art, 148))
            self.hero_title_label.setText(media_path.name)
        else:
            self.mixer_art_label.setPixmap(_bytes_to_pixmap(raw_art, 68))
            if title:
                self.mixer_title_label.setText(title)
            self.mixer_meta_label.setText(meta or media_path.name)

    def _build_ui(self) -> None:
        self.stack = QStackedWidget()

        # --- Page 0: Minimal Landing / Drop Screen (left) + Inline Library (right) ---
        landing_page = QWidget()
        self.landing_bg = ScatteredIconsBackground(seed=11, parent=landing_page)
        landing_outer = QVBoxLayout(landing_page)
        landing_outer.setContentsMargins(36, 36, 36, 18)
        landing_outer.setSpacing(12)

        landing_layout = QHBoxLayout()
        landing_layout.setContentsMargins(0, 0, 0, 0)
        landing_layout.setSpacing(28)

        left_wrap = QVBoxLayout()
        left_wrap.addStretch(1)
        self.drop_zone = DropZoneWidget()
        self.drop_zone.file_dropped.connect(self._on_file_selected)
        self.drop_zone.browse_clicked.connect(self._on_browse_clicked)
        left_wrap.addWidget(self.drop_zone, alignment=Qt.AlignmentFlag.AlignCenter)
        left_wrap.addStretch(1)

        self.library_panel = LibraryPanel()
        self.library_panel.project_opened.connect(self._open_library_project)
        self.library_panel.project_deleted.connect(self._delete_library_project)
        self._refresh_library_panel()

        landing_layout.addLayout(left_wrap, stretch=1)
        landing_layout.addWidget(self.library_panel, stretch=1)

        from datetime import datetime

        current_year = datetime.now().year
        self.credit_label = QLabel(
            '<span style="color:#8c96a6; font-style:italic;">Made with </span>'
            '<span style="color:#f472b6;">&#9829;</span>'
            '<span style="color:#8c96a6; font-style:italic;"> for the music inside every track</span>'
            '<span style="color:#3a4454;">&nbsp;&nbsp;&bull;&nbsp;&nbsp;</span>'
            f'<span style="color:#64748b;">&copy; {current_year}</span>'
            '&nbsp;'
            '<a href="https://www.linkedin.com/in/sharmarajat532/" '
            'style="color:#cbd5e1; font-weight:600; font-style:normal; text-decoration:none;">'
            'Rajat Sharma</a>'
        )
        self.credit_label.setTextFormat(Qt.TextFormat.RichText)
        self.credit_label.setOpenExternalLinks(True)
        self.credit_label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.credit_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.credit_label.setStyleSheet(
            "font-size: 12px; background: transparent; padding: 6px 0px 2px 0px; letter-spacing: 0.4px;"
        )

        landing_outer.addLayout(landing_layout, stretch=1)
        landing_outer.addWidget(self.credit_label)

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
        self.mixer_title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.mixer_title_label.setStyleSheet(
            "font-size: 22px; font-weight: 600; color: #eef1f6; background: transparent;"
        )
        self.mixer_meta_label = QLabel("")
        self.mixer_meta_label.setTextFormat(Qt.TextFormat.PlainText)
        self.mixer_meta_label.setStyleSheet(
            "font-size: 13px; color: #8c96a6; background: transparent;"
        )
        meta_col.addWidget(self.mixer_title_label)
        meta_col.addWidget(self.mixer_meta_label)

        self.mixer_export_btn = QPushButton("Export")
        self.mixer_export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mixer_export_btn.clicked.connect(self._on_export_clicked)

        self.mixer_new_track_btn = QPushButton("New Track")
        self.mixer_new_track_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mixer_new_track_btn.clicked.connect(self._on_new_track)

        mh_layout.addWidget(self.mixer_art_label)
        mh_layout.addLayout(meta_col, stretch=1)
        mh_layout.addWidget(self.mixer_export_btn)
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
        self.hero_title_label.setTextFormat(Qt.TextFormat.PlainText)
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

        # Animated processing card (shown while separating or exporting)
        self.processing_card = ProcessingWidget()
        self.processing_card.setVisible(False)
        main_layout.addWidget(self.processing_card, stretch=1)

        # Floating bottom-right toast notification for export completion
        self.toast = ToastNotification(self)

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

        # Practice controls bar: Scale Identifier, Scale Changer, Tempo Changer, Chord Identifier
        self.practice_bar = QFrame()
        self.practice_bar.setObjectName("TransportBar")
        self.practice_bar.setVisible(False)
        p_layout = QHBoxLayout(self.practice_bar)
        p_layout.setContentsMargins(14, 6, 14, 6)
        p_layout.setSpacing(14)

        # Key / Scale identifier + semitone changer
        self.key_label = QLabel("Key: —")
        self.key_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; color: #eef1f6; background: transparent;"
        )
        self.key_down_btn = QPushButton("−")
        self.key_down_btn.setFixedSize(28, 26)
        self.key_down_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_down_btn.setStyleSheet("padding: 0px; font-weight: 600;")
        self.key_down_btn.clicked.connect(lambda: self._adjust_key(-1))

        self.key_shift_label = QLabel("0 st")
        self.key_shift_label.setFixedWidth(40)
        self.key_shift_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.key_shift_label.setObjectName("Muted")

        reset_icon = make_ui_icon("reset", "#cbd5e1", 15)

        self.key_up_btn = QPushButton("+")
        self.key_up_btn.setFixedSize(28, 26)
        self.key_up_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_up_btn.setStyleSheet("padding: 0px; font-weight: 600;")
        self.key_up_btn.clicked.connect(lambda: self._adjust_key(1))

        self.key_reset_btn = QPushButton()
        self.key_reset_btn.setIcon(reset_icon)
        self.key_reset_btn.setIconSize(QSize(15, 15))
        self.key_reset_btn.setFixedSize(28, 26)
        self.key_reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_reset_btn.setToolTip("Reset key")
        self.key_reset_btn.setStyleSheet("padding: 0px;")
        self.key_reset_btn.clicked.connect(self._reset_key)

        # Tempo / Speed slider + multiplier
        self.tempo_label = QLabel("Tempo: —")
        self.tempo_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; color: #eef1f6; background: transparent;"
        )
        self.tempo_slider = QSlider(Qt.Orientation.Horizontal)
        self.tempo_slider.setRange(50, 200)
        self.tempo_slider.setValue(100)
        self.tempo_slider.setFixedWidth(150)
        self.tempo_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tempo_slider.valueChanged.connect(self._on_tempo_slider_changed)

        self.tempo_rate_label = QLabel("1.00×")
        self.tempo_rate_label.setFixedWidth(48)
        self.tempo_rate_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tempo_rate_label.setObjectName("Muted")

        self.tempo_reset_btn = QPushButton()
        self.tempo_reset_btn.setIcon(reset_icon)
        self.tempo_reset_btn.setIconSize(QSize(15, 15))
        self.tempo_reset_btn.setFixedSize(28, 26)
        self.tempo_reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tempo_reset_btn.setToolTip("Reset tempo")
        self.tempo_reset_btn.setStyleSheet("padding: 0px;")
        self.tempo_reset_btn.clicked.connect(self._reset_tempo)

        # Chords button opening the floating cloud panel
        self.chords_btn = QPushButton("Chords: —")
        self.chords_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chords_btn.setStyleSheet("font-weight: 600; color: #a78bfa; padding: 6px 14px;")
        self.chords_btn.clicked.connect(self._toggle_chord_cloud)
        self.chord_cloud = ChordCloudPanel(self)

        p_layout.addWidget(self.key_label)
        p_layout.addWidget(self.key_down_btn)
        p_layout.addWidget(self.key_shift_label)
        p_layout.addWidget(self.key_up_btn)
        p_layout.addWidget(self.key_reset_btn)
        p_layout.addSpacing(16)
        p_layout.addWidget(self.tempo_label)
        p_layout.addWidget(self.tempo_slider)
        p_layout.addWidget(self.tempo_rate_label)
        p_layout.addWidget(self.tempo_reset_btn)
        p_layout.addStretch(1)
        p_layout.addWidget(self.chords_btn)
        main_layout.addWidget(self.practice_bar)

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

        # Custom frameless title bar (draggable, with Minimize and Close buttons)
        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        self.title_bar = QFrame()
        self.title_bar.setFixedHeight(36)
        self.title_bar.setStyleSheet("QFrame { background-color: #0d0f12; border: none; }")
        tb_layout = QHBoxLayout(self.title_bar)
        tb_layout.setContentsMargins(14, 0, 0, 0)
        tb_layout.setSpacing(8)

        tb_icon = QLabel()
        tb_icon.setFixedSize(18, 18)
        tb_icon.setPixmap(create_app_icon().pixmap(18, 18))
        tb_title = QLabel(APP_NAME)
        tb_title.setStyleSheet("color: #94a3b8; font-size: 12px; font-weight: 500; background: transparent;")

        self.min_btn = QPushButton("−")
        self.min_btn.setFixedSize(44, 36)
        self.min_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.min_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #cbd5e1; border: none; font-size: 15px; padding: 0px; } "
            "QPushButton:hover { background-color: #1c212b; }"
        )
        self.min_btn.clicked.connect(self.showMinimized)

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(44, 36)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #cbd5e1; border: none; font-size: 16px; padding: 0px; } "
            "QPushButton:hover { background-color: #d9434e; color: #ffffff; }"
        )
        self.close_btn.clicked.connect(self.close)

        tb_layout.addWidget(tb_icon)
        tb_layout.addWidget(tb_title)
        tb_layout.addStretch(1)
        tb_layout.addWidget(self.min_btn)
        tb_layout.addWidget(self.close_btn)

        def _tb_press(ev: object) -> None:
            if hasattr(ev, "button") and ev.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
                self._drag_pos = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()  # type: ignore[attr-defined]

        def _tb_move(ev: object) -> None:
            if self._drag_pos is not None and hasattr(ev, "buttons") and ev.buttons() & Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
                self.move(ev.globalPosition().toPoint() - self._drag_pos)  # type: ignore[attr-defined]

        def _tb_release(_ev: object) -> None:
            self._drag_pos = None

        self.title_bar.mousePressEvent = _tb_press  # type: ignore[method-assign]
        self.title_bar.mouseMoveEvent = _tb_move  # type: ignore[method-assign]
        self.title_bar.mouseReleaseEvent = _tb_release  # type: ignore[method-assign]

        shell_layout.addWidget(self.title_bar)
        shell_layout.addWidget(self.stack, stretch=1)
        self.setCentralWidget(shell)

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

    def _switch_to_page(self, index: int, delay_ms: int = 100) -> None:
        """Switch stacked pages with a smooth opacity fade-in animation (default 0.1s delay)."""
        if self._page_anim is not None:
            self._page_anim.stop()
            self._page_anim = None
        self.stack.setCurrentIndex(index)
        self._sync_background_geometry()
        page = self.stack.currentWidget()
        if page is None:
            return
        effect = QGraphicsOpacityEffect(page)
        effect.setOpacity(0.0)
        page.setGraphicsEffect(effect)

        def _start() -> None:
            if page.graphicsEffect() is not effect:
                return
            anim = QPropertyAnimation(effect, b"opacity", self)
            anim.setDuration(260)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.finished.connect(lambda: page.setGraphicsEffect(None))
            self._page_anim = anim
            anim.start()

        if delay_ms > 0:
            QTimer.singleShot(delay_ms, _start)
        else:
            _start()

    def _on_new_track(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        self._stems_load_gen += 1
        self._media_req_id += 1
        self._timer.stop()
        self.chord_cloud.hide()
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.player.stop()
        self.player.tempo_rate = 1.0
        self.player.pitch_semitones = 0
        self._semitones = 0
        self._tempo_rate = 1.0
        self.tempo_slider.blockSignals(True)
        self.tempo_slider.setValue(100)
        self.tempo_slider.blockSignals(False)
        self._base_key = None
        self._base_bpm = None
        self._chords = []
        self._chord_cloud_signature = ()
        self._last_active_chord = ""
        self._last_time_text = ""
        self._last_slider_val = -1
        self._last_playhead_ratio = -1.0
        self.mixer.clear()
        self._clear_stem_strips()
        self._selected_file = None
        self.play_btn.setEnabled(False)
        self.play_btn.setIcon(self._play_icon)
        self.stop_btn.setEnabled(False)
        self.seek_slider.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.mixer_header.setVisible(False)
        self.practice_bar.setVisible(False)
        self.transport_bar.setVisible(False)
        self._refresh_library_panel()
        self._switch_to_page(0, delay_ms=100)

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
        self.hero_art_widget.set_pixmap(create_app_icon().pixmap(148, 148))
        self.hero_title_label.setText(self._selected_file.name)
        self._request_media_info(self._selected_file, target="hero")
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
        self.practice_bar.setVisible(False)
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
        self._worker.device_detected.connect(self._on_device_ready)
        self._worker.finished_ok.connect(self._on_separation_done)
        self._worker.failed.connect(self._on_separation_failed)
        self._worker.cancelled.connect(self._on_separation_cancelled)
        self._worker.start()

    def _on_cancel_clicked(self) -> None:
        if self._worker:
            self.processing_card.message_label.setText("Cancelling...")
            self._worker.cancel()

    def _on_progress(self, progress: SeparationProgress) -> None:
        self.progress_bar.setValue(int(progress.percent))
        self.processing_card.update_from_backend(progress.percent, progress.message)

    def _on_separation_done(self, payload: object) -> None:
        bpm: Optional[float] = None
        key: Optional[str] = None
        chords: list[ChordSegment] = []
        if isinstance(payload, tuple) and len(payload) == 5:
            result, cached_wav_path, bpm, key, chords = payload
        elif isinstance(payload, tuple) and len(payload) == 2:
            result, cached_wav_path = payload
        else:
            result, cached_wav_path = payload, self._selected_file
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.header.setVisible(False)
        self.back_btn.setVisible(False)
        if self._selected_file is not None:
            cache_key = self._media_cache_key(self._selected_file)
            cached = self._media_cache.get(cache_key) if cache_key is not None else None
            if cached is not None:
                raw_art, saved_title, saved_meta = cached
                self.mixer_art_label.setPixmap(_bytes_to_pixmap(raw_art, 68))
                self.mixer_title_label.setText(saved_title)
                self.mixer_meta_label.setText(saved_meta or self._selected_file.name)
            else:
                saved_title = self._selected_file.stem
                self.mixer_art_label.setPixmap(create_app_icon().pixmap(68, 68))
                self.mixer_title_label.setText(saved_title)
                self.mixer_meta_label.setText(self._selected_file.name)
                self._request_media_info(self._selected_file, target="mixer")
        else:
            saved_title = "Untitled"
        self.mixer_header.setVisible(True)
        self.stems_scroll.setVisible(True)
        self.transport_bar.setVisible(True)
        self.practice_bar.setVisible(True)
        self._semitones = 0
        self._tempo_rate = 1.0
        self.player.pitch_semitones = 0
        self.player.tempo_rate = 1.0
        self.tempo_slider.blockSignals(True)
        self.tempo_slider.setValue(100)
        self.tempo_slider.blockSignals(False)
        self._base_key = key
        self._base_bpm = bpm
        self._chords = chords
        self._chord_cloud_signature = ()
        self._last_active_chord = ""
        self._refresh_practice_labels()
        self._update_active_chord(0.0)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.separate_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setVisible(False)
        self._load_stems_into_mixer(result.stems)
        # Auto-save separated track into local SQLite project library (duration from WAV header)
        if self._selected_file is not None:
            try:
                duration_s = 0.0
                if cached_wav_path is not None and Path(cached_wav_path).exists():
                    duration_s = float(sf.info(str(cached_wav_path)).duration)
                self.library.save_project(
                    title=saved_title,
                    source_path=self._selected_file,
                    stem_dir=result.output_dir,
                    preset_key=result.preset_key,
                    duration_seconds=duration_s,
                    bpm=bpm,
                    musical_key=key,
                    mixer_state={
                        "chords": [
                            {
                                "start_seconds": float(c.start_seconds),
                                "end_seconds": float(c.end_seconds),
                                "chord": str(c.chord),
                            }
                            for c in chords
                        ]
                    },
                )
            except Exception:
                pass
        if bpm is None and key is None and cached_wav_path is not None:
            self._start_analysis_background(Path(cached_wav_path))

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
        while self.stems_layout.count() > 0:
            item = self.stems_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _adjust_key(self, delta: int) -> None:
        self._semitones = max(-12, min(12, self._semitones + delta))
        self.player.pitch_semitones = self._semitones
        self._refresh_practice_labels()
        self._update_active_chord(self.player.position_seconds)

    def _reset_key(self) -> None:
        if self._semitones == 0:
            return
        self._semitones = 0
        self.player.pitch_semitones = 0
        self._refresh_practice_labels()
        self._update_active_chord(self.player.position_seconds)

    def _on_tempo_slider_changed(self, value: int) -> None:
        self._tempo_rate = round(value / 100.0, 2)
        self.player.tempo_rate = self._tempo_rate
        self._refresh_practice_labels()

    def _reset_tempo(self) -> None:
        self._tempo_rate = 1.0
        self.player.tempo_rate = 1.0
        self.tempo_slider.blockSignals(True)
        self.tempo_slider.setValue(100)
        self.tempo_slider.blockSignals(False)
        self._refresh_practice_labels()

    def _on_analysis_ready(self, bpm: object, key: object, chords: object) -> None:
        self._base_bpm = bpm  # type: ignore[assignment]
        self._base_key = key  # type: ignore[assignment]
        self._chords = chords  # type: ignore[assignment]
        self._chord_cloud_signature = ()
        self._last_active_chord = ""
        self._refresh_practice_labels()
        self._update_active_chord(self.player.position_seconds)

    def _toggle_chord_cloud(self) -> None:
        if self.chord_cloud.isVisible():
            self.chord_cloud.hide()
            return
        self.chord_cloud.adjustSize()
        pos = self.chords_btn.mapToGlobal(self.chords_btn.rect().bottomRight())
        pos.setX(pos.x() - self.chord_cloud.width())
        pos.setY(pos.y() + 6)
        self.chord_cloud.move(pos)
        self.chord_cloud.show()

    def _refresh_practice_labels(self) -> None:
        if self._base_key:
            display_key = transpose_key_label(self._base_key, self._semitones)
            self.key_label.setText(f"Key: {display_key}")
        else:
            self.key_label.setText("Key: —")
        sign = "+" if self._semitones > 0 else ""
        self.key_shift_label.setText(f"{sign}{self._semitones} st")

        if self._base_bpm is not None:
            scaled_bpm = round(self._base_bpm * self._tempo_rate, 1)
            self.tempo_label.setText(f"Tempo: {scaled_bpm} BPM")
        else:
            self.tempo_label.setText("Tempo: —")
        self.tempo_rate_label.setText(f"{self._tempo_rate:.2f}×")

    def _update_active_chord(self, pos_seconds: float) -> None:
        if not self._chords:
            if self._chord_cloud_signature != ("empty",):
                self._chord_cloud_signature = ("empty",)
                self._last_active_chord = ""
                self.chords_btn.setText("Chords: —")
                self.chord_cloud.set_chords([], "")
            return
        active = self._chords[0].chord
        for seg in self._chords:
            if seg.start_seconds <= pos_seconds < seg.end_seconds:
                active = seg.chord
                break
        if self._semitones != 0:
            active = transpose_chord_label(active, self._semitones)

        sig = (self._semitones, tuple(c.chord for c in self._chords))
        if sig != self._chord_cloud_signature:
            self._chord_cloud_signature = sig
            all_chords = [
                transpose_chord_label(c.chord, self._semitones) if self._semitones else c.chord
                for c in self._chords
            ]
            self.chord_cloud.set_chords(all_chords, active)
            self._last_active_chord = active
            self.chords_btn.setText(f"Chords: {active}")
        elif active != self._last_active_chord:
            self._last_active_chord = active
            self.chords_btn.setText(f"Chords: {active}")
            self.chord_cloud.set_active_chord(active)

    def _start_analysis_background(self, wav_path: Path) -> None:
        def _worker() -> None:
            try:
                bpm, key, chords = analyze_track_features(wav_path)
                self._analysis_ready.emit(bpm, key, chords)
            except Exception:
                # librosa is optional; log failure for diagnostics and leave placeholders
                _log_analysis_error(self.config)

        threading.Thread(target=_worker, daemon=True).start()

    def _load_preview_mixer(self, preset_key: str = "6-stem") -> None:
        """Populate the mixer UI directly with mock waveforms for instant UI preview."""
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
        self.practice_bar.setVisible(True)
        self._base_key = "A minor"
        self._base_bpm = 120.0
        self._semitones = 0
        self._tempo_rate = 1.0
        self.player.pitch_semitones = 0
        self.player.tempo_rate = 1.0
        self.tempo_slider.blockSignals(True)
        self.tempo_slider.setValue(100)
        self.tempo_slider.blockSignals(False)
        self._chords = [
            ChordSegment(0.0, 4.0, "Am"),
            ChordSegment(4.0, 8.0, "F"),
            ChordSegment(8.0, 12.0, "C"),
            ChordSegment(12.0, 16.0, "G"),
        ]
        self._chord_cloud_signature = ()
        self._last_active_chord = ""
        self._refresh_practice_labels()
        self._update_active_chord(0.0)

        preset = PRESETS.get(preset_key, PRESETS[DEFAULT_PRESET_KEY])
        rng = np.random.default_rng(42)
        for idx, stem_name in enumerate(_sort_stem_names(preset.stems)):
            x = np.linspace(0.0, 12.0, 160)
            peaks = np.abs(np.sin(x + idx * 0.9)) * rng.uniform(0.35, 1.0, size=160)
            peaks = peaks.astype(np.float32)

            strip = StemStripWidget(stem_name)
            strip.set_waveform_peaks(peaks)
            strip.set_playhead_progress(0.28)
            self._stem_strips.append(strip)
            self.stems_layout.addWidget(strip)

        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.seek_slider.setEnabled(True)
        self.seek_slider.setValue(280)
        self.time_label.setText("01:12 / 04:18")
        self.stack.setCurrentIndex(1)

    def _refresh_library_panel(self) -> None:
        if hasattr(self, "library_panel"):
            self.library_panel.set_projects(self.library.list_projects())

    def _delete_library_project(self, project_id: int) -> None:
        self.library.delete_project(project_id)
        self._refresh_library_panel()

    def _open_library_project(self, proj: object) -> None:
        stem_dir = Path(str(getattr(proj, "stem_dir", ""))).expanduser().resolve()
        if not stem_dir.exists() or not stem_dir.is_dir():
            QMessageBox.warning(self, "Missing Files", f"Stem folder not found:\n{stem_dir}")
            return

        stems = {
            p.stem: p.resolve()
            for p in sorted(stem_dir.glob("*.wav"))
            if p.is_file() and p.resolve().is_relative_to(stem_dir)
        }
        if not stems:
            QMessageBox.warning(self, "No Stems", f"No WAV stems found in:\n{stem_dir}")
            return

        src = Path(str(getattr(proj, "source_path", "")))
        self._selected_file = src if src.exists() else None
        title = str(getattr(proj, "title", "Untitled"))
        self.mixer_art_label.setPixmap(create_app_icon().pixmap(68, 68))
        self.mixer_title_label.setText(title)
        self.mixer_meta_label.setText(str(getattr(proj, "preset_key", "")))
        if src.exists():
            self._request_media_info(src, target="mixer")

        self.ready_card.setVisible(False)
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.header.setVisible(False)
        self.back_btn.setVisible(False)
        self.mixer_header.setVisible(True)
        self.stems_scroll.setVisible(True)
        self.transport_bar.setVisible(True)
        self.practice_bar.setVisible(True)
        self._semitones = 0
        self._tempo_rate = 1.0
        self.player.pitch_semitones = 0
        self.player.tempo_rate = 1.0
        self.tempo_slider.blockSignals(True)
        self.tempo_slider.setValue(100)
        self.tempo_slider.blockSignals(False)
        self._base_bpm = getattr(proj, "bpm", None)
        self._base_key = getattr(proj, "musical_key", None)
        saved_state = getattr(proj, "mixer_state", {}) or {}
        saved_chords = saved_state.get("chords", []) if isinstance(saved_state, dict) else []
        self._chords = [
            ChordSegment(
                float(c["start_seconds"]),
                float(c["end_seconds"]),
                str(c["chord"]),
            )
            for c in saved_chords
            if isinstance(c, dict) and "chord" in c
        ]
        self._chord_cloud_signature = ()
        self._last_active_chord = ""
        self._refresh_practice_labels()
        self._update_active_chord(0.0)
        self._load_stems_into_mixer(stems)
        if not self._chords and src.exists():
            self._start_analysis_background(src)
        self._switch_to_page(1)

    def _tick_export_anim(self) -> None:
        self._export_pct = min(92.0, self._export_pct + 11.0)
        self.processing_card.set_percent(self._export_pct)
        self._export_msg_idx = (self._export_msg_idx + 1) % len(self._EXPORT_MESSAGES)
        self.processing_card.message_label.setText(self._EXPORT_MESSAGES[self._export_msg_idx])

    def _on_export_clicked(self) -> None:
        if self._exporting:
            return
        stem_names = self.mixer.stem_names
        if not stem_names and not self._current_stem_paths:
            QMessageBox.information(self, "Export", "Separate a track before exporting.")
            return

        music_root = Path.home() / "Music"
        dlg = ExportDialog(
            stem_names=stem_names or list(self._current_stem_paths.keys()),
            default_dir=str(music_root),
            parent=self,
        )
        if dlg.exec() != ExportDialog.DialogCode.Accepted:
            return

        mode, stem_name, fmt, out_dir_str = dlg.get_options()
        base_root = Path(out_dir_str).expanduser().resolve() if out_dir_str else music_root.resolve()
        raw_title = self.mixer_title_label.text().strip() or (
            self._selected_file.stem if self._selected_file else "track"
        )
        safe_title = sanitize_filename_component(raw_title, fallback="track")
        out_dir = resolve_safe_child_path(base_root, safe_title, fallback="track")
        ext = EXPORT_FORMATS.get(fmt.lower(), {}).get("ext", f".{fmt.lower()}")
        stem_paths = dict(self._current_stem_paths)
        rate = self._tempo_rate
        semi = self._semitones

        if mode == "mix":
            target_stem_name = f"{safe_title}_mix"
        elif mode == "single" and stem_name:
            safe_stem = sanitize_filename_component(stem_name, fallback="stem")
            target_stem_name = f"{safe_title}_{safe_stem}"
        else:
            target_stem_name = safe_title

        # Check for already-existing output files and prompt Replace vs New Name
        while True:
            if mode == "all":
                existing = [
                    p.name
                    for s in stem_paths.keys()
                    for p in [
                        resolve_safe_child_path(
                            out_dir, sanitize_filename_component(s, fallback="stem"), fallback="stem"
                        ).with_suffix(ext)
                    ]
                    if p.exists()
                ]
                suggested = f"{safe_title}_copy"
            else:
                candidate = resolve_safe_child_path(out_dir, target_stem_name, fallback="export").with_suffix(ext)
                existing = [candidate.name] if candidate.exists() else []
                suggested = f"{target_stem_name}_copy"

            if not existing:
                break

            conflict_dlg = ExportConflictDialog(
                existing_names=existing,
                suggested_name=suggested,
                is_multi=(mode == "all"),
                parent=self,
            )
            if conflict_dlg.exec() != ExportConflictDialog.DialogCode.Accepted:
                return
            action, entered = conflict_dlg.get_result()
            if action == "replace":
                break
            if action == "rename":
                cleaned = sanitize_filename_component(entered or suggested, fallback=suggested)
                if mode == "all":
                    out_dir = resolve_safe_child_path(base_root, cleaned, fallback=suggested)
                else:
                    # Strip extension if user typed one
                    if cleaned.lower().endswith(ext.lower()):
                        cleaned = cleaned[: -len(ext)]
                    target_stem_name = sanitize_filename_component(cleaned, fallback=suggested)
            else:
                return

        mode_label = (
            "All Stems"
            if mode == "all"
            else (f"Stem: {stem_name.title()}" if mode == "single" and stem_name else "Custom Mix")
        )
        choice_summary = f"{mode_label}  •  {fmt.upper()}"
        if mode == "mix" and (semi != 0 or abs(rate - 1.0) > 1e-4):
            choice_summary += f"  •  {semi:+d} st  •  {rate:.2f}×"

        self._exporting = True
        self.mixer_export_btn.setEnabled(False)
        self.mixer_export_btn.setText("Exporting...")
        # Show animated exporting screen with selected choices + creative messages
        self.mixer_header.setVisible(False)
        self.transport_bar.setVisible(False)
        self.practice_bar.setVisible(False)
        self.stems_scroll.setVisible(False)
        self.processing_card.title_label.setText(f"Exporting: {choice_summary}")
        self.processing_card.start()
        self.processing_card.message_label.setText(self._EXPORT_MESSAGES[0])
        self.processing_card.set_percent(35.0)
        self.processing_card.setVisible(True)

        self._export_msg_idx = 0
        self._export_pct = 35.0
        self._export_anim_timer.start()

        def _worker() -> None:
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                if mode == "all":
                    if not stem_paths:
                        raise ExportError("No separated stem files are available to export.")
                    export_all_stems(stem_paths, out_dir, fmt=fmt)
                    self._export_done.emit(f"Saved all stems to:\n{out_dir}")
                elif mode == "single" and stem_name:
                    if stem_name not in stem_paths:
                        raise ExportError(f"Stem '{stem_name}' is not available.")
                    data, file_sr = sf.read(str(stem_paths[stem_name]), dtype="float32", always_2d=True)
                    dest = export_audio_array(
                        data,
                        resolve_safe_child_path(out_dir, target_stem_name, fallback="stem"),
                        sample_rate=file_sr,
                        fmt=fmt,
                    )
                    self._export_done.emit(f"Exported stem to:\n{dest}")
                else:
                    dest = export_mixer_streaming(
                        self.mixer,
                        resolve_safe_child_path(out_dir, target_stem_name, fallback="mix"),
                        fmt=fmt,
                        rate=rate,
                        semitones=semi,
                    )
                    self._export_done.emit(f"Exported custom mix to:\n{dest}")
            except Exception as exc:
                self._export_failed.emit(str(exc))

        t = threading.Thread(target=_worker, daemon=True)
        self._export_thread = t
        t.start()

    def _restore_mixer_after_export(self) -> None:
        self._exporting = False
        self._export_thread = None
        self._export_anim_timer.stop()
        self.processing_card.stop()
        self.processing_card.setVisible(False)
        self.processing_card.title_label.setText("Separating your track")
        self.mixer_header.setVisible(True)
        self.transport_bar.setVisible(True)
        self.practice_bar.setVisible(True)
        self.stems_scroll.setVisible(True)
        self.mixer_export_btn.setEnabled(self.mixer.num_frames > 0 or bool(self._current_stem_paths))
        self.mixer_export_btn.setText("Export")

    def _on_export_done(self, message: str) -> None:
        self._restore_mixer_after_export()
        self.toast.show_message("Fresh off the studio desk!", message, timeout_ms=7000)

    def _on_export_failed(self, message: str) -> None:
        self._restore_mixer_after_export()
        QMessageBox.critical(self, "Export Failed", message)

    def _load_stems_into_mixer(self, stems: dict[str, Path]) -> None:
        self._stems_load_gen += 1
        gen = self._stems_load_gen
        target_sr = self.mixer.sample_rate
        self._current_stem_paths = dict(stems)
        self._timer.stop()
        self.player.stop()
        self.mixer.clear()
        self._clear_stem_strips()
        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.seek_slider.setEnabled(False)
        self.mixer_export_btn.setEnabled(False)
        self._last_time_text = ""
        self._last_slider_val = -1
        self._last_playhead_ratio = -1.0

        stem_items = list(stems.items())

        def _worker() -> None:
            loaded_arrays: dict[str, np.ndarray] = {}
            loaded_peaks: dict[str, np.ndarray] = {}
            for stem_name, stem_path in stem_items:
                if gen != self._stems_load_gen:
                    return
                try:
                    data, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
                    if sr != target_sr:
                        data = _ensure_stereo_and_resample(data, sr, target_sr, target_channels=2)
                    loaded_arrays[stem_name] = data
                    loaded_peaks[stem_name] = compute_waveform_peaks(data, num_bins=160)
                except Exception:
                    continue
            if gen == self._stems_load_gen:
                self._stems_ready.emit(gen, loaded_arrays, loaded_peaks)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_stems_ready(self, gen: int, stem_arrays: object, stem_peaks: object) -> None:
        if gen != self._stems_load_gen:
            return
        arrays = stem_arrays if isinstance(stem_arrays, dict) else {}
        peaks_map = stem_peaks if isinstance(stem_peaks, dict) else {}
        self.mixer.clear()
        self._clear_stem_strips()
        for stem_name in _sort_stem_names(arrays.keys()):
            data = arrays[stem_name]
            self.mixer.load_stem(stem_name, data)
            strip = StemStripWidget(stem_name)
            strip.set_waveform_peaks(peaks_map[stem_name])
            strip.volume_changed.connect(self.mixer.set_volume)
            strip.mute_toggled.connect(self.mixer.set_mute)
            strip.solo_toggled.connect(self.mixer.set_solo)
            strip.pan_changed.connect(self.mixer.set_pan)
            strip.seek_requested.connect(self._on_waveform_seek)
            self._stem_strips.append(strip)
            self.stems_layout.addWidget(strip)

        has_audio = self.mixer.num_frames > 0
        self.play_btn.setEnabled(has_audio)
        self.stop_btn.setEnabled(has_audio)
        self.seek_slider.setEnabled(has_audio)
        self.mixer_export_btn.setEnabled(has_audio)
        self._update_transport_ui()

    def _on_waveform_seek(self, ratio: float) -> None:
        duration = self.mixer.duration_seconds
        if duration > 0:
            self.player.seek(ratio * duration)
            self._update_transport_ui()

    def _on_play_pause(self) -> None:
        if self.player.is_playing:
            self.player.pause()
            self._timer.stop()
            self.play_btn.setIcon(self._play_icon)
        else:
            self.player.play()
            self.play_btn.setIcon(self._pause_icon)
            self._timer.start()

    def _on_stop(self) -> None:
        self.player.stop()
        self._timer.stop()
        self.play_btn.setIcon(self._play_icon)
        self._update_transport_ui()

    def _on_seek_released(self) -> None:
        self._seeking = False
        duration = self.mixer.duration_seconds
        if duration > 0:
            self.player.seek((self.seek_slider.value() / 1000.0) * duration)
            self._update_transport_ui()

    def _update_transport_ui(self) -> None:
        duration = self.mixer.duration_seconds
        pos = self.player.position_seconds
        time_text = f"{_format_time(pos)} / {_format_time(duration)}"
        if time_text != self._last_time_text:
            self._last_time_text = time_text
            self.time_label.setText(time_text)
        if self._chords:
            self._update_active_chord(pos)
        if not self._seeking and duration > 0:
            ratio = pos / duration
            slider_val = int(ratio * 1000)
            if slider_val != self._last_slider_val:
                self._last_slider_val = slider_val
                self.seek_slider.setValue(slider_val)
            if abs(ratio - self._last_playhead_ratio) >= 1e-4:
                self._last_playhead_ratio = ratio
                for strip in self._stem_strips:
                    strip.set_playhead_progress(ratio)
        if not self.player.is_playing:
            self.play_btn.setIcon(self._play_icon)
            if self._timer.isActive():
                self._timer.stop()

    def _is_busy(self) -> bool:
        return self._exporting or bool(self._worker and self._worker.isRunning())

    def dragEnterEvent(self, event: object) -> None:
        if not self._is_busy() and hasattr(event, "mimeData") and event.mimeData().hasUrls():  # type: ignore[attr-defined]
            event.acceptProposedAction()  # type: ignore[attr-defined]
            if hasattr(self, "drop_zone"):
                self.drop_zone.icon_widget.set_glow(True)
        else:
            event.ignore()  # type: ignore[attr-defined]

    def dragLeaveEvent(self, event: object) -> None:
        if hasattr(self, "drop_zone"):
            self.drop_zone.icon_widget.set_glow(False)

    def dropEvent(self, event: object) -> None:
        if hasattr(self, "drop_zone"):
            self.drop_zone.icon_widget.set_glow(False)
        if self._is_busy():
            event.ignore()  # type: ignore[attr-defined]
            return
        urls = event.mimeData().urls() if hasattr(event, "mimeData") else []  # type: ignore[attr-defined]
        if urls:
            local_path = urls[0].toLocalFile()
            if local_path:
                self._on_file_selected(local_path)
                event.acceptProposedAction()  # type: ignore[attr-defined]

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        self._sync_background_geometry()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._sync_background_geometry()
        if hasattr(self, "toast") and self.toast.isVisible():
            self.toast.reposition()

    def closeEvent(self, event: object) -> None:
        self._stems_load_gen += 1
        self._media_req_id += 1
        self._timer.stop()
        self._export_anim_timer.stop()
        self.player.stop()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        if self._export_thread is not None and self._export_thread.is_alive():
            self._export_thread.join(timeout=2.0)
        self.library.close()
        super().closeEvent(event)  # type: ignore[arg-type]
