"""Full automated desktop UI demo walkthrough for recording with Windows Snipping Tool.

Usage:
    Full demo (separates static/test-audio.mp3, then walks through mixer & export):
        .\.venv\Scripts\python.exe scripts\run_demo.py

    Fast preview mode (skips AI separation and loads the 6-stem preview mixer):
        .\.venv\Scripts\python.exe scripts\run_demo.py --preview

Steps:
    1. Window opens (1280x800) with a 5-second grace period — press Win + Shift + R to start recording.
    2. Loads static/test-audio.mp3 and runs real stem separation (or 6-stem preview with --preview).
    3. Walks through stem Mute / Solo buttons and volume sliders.
    4. Toggles the Chord Cloud panel.
    5. Plays & pauses the transport bar.
    6. Opens the Export dialog briefly, then closes it.
    7. Returns to the Home / Drop Zone.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
TEST_AUDIO = REPO_ROOT / "static" / "test-audio.mp3"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stem_separator.config import AppConfig  # noqa: E402
from stem_separator.ui.main_window import MainWindow  # noqa: E402
from stem_separator.ui.widgets import create_app_icon  # noqa: E402


def _schedule(delay_ms: int, label: str, fn) -> None:
    def _runner() -> None:
        print(f"[DEMO] {label}")
        fn()

    QTimer.singleShot(delay_ms, _runner)


def _toggle_strip_mute(window: MainWindow, index: int) -> None:
    if index < len(window._stem_strips):
        strip = window._stem_strips[index]
        for attr in ("mute_btn", "_mute_btn", "btn_mute"):
            btn = getattr(strip, attr, None)
            if btn is not None and hasattr(btn, "click"):
                btn.click()
                return


def _toggle_strip_solo(window: MainWindow, index: int) -> None:
    if index < len(window._stem_strips):
        strip = window._stem_strips[index]
        for attr in ("solo_btn", "_solo_btn", "btn_solo"):
            btn = getattr(strip, attr, None)
            if btn is not None and hasattr(btn, "click"):
                btn.click()
                return


def _set_strip_volume(window: MainWindow, index: int, value: int) -> None:
    if index < len(window._stem_strips):
        strip = window._stem_strips[index]
        for attr in ("volume_slider", "_volume_slider", "slider"):
            slider = getattr(strip, attr, None)
            if slider is not None and hasattr(slider, "setValue"):
                slider.setValue(value)
                return


def _close_active_modal() -> None:
    modal = QApplication.activeModalWidget()
    if modal is not None:
        modal.close()


def _run_mixer_walkthrough(window: MainWindow) -> None:
    """Showcase mixer controls, chord cloud, transport, export dialog, and home screen."""
    # Toggle Mute on first stem (Vocals) and restore
    _schedule(1500, "Toggling Mute on first stem...", lambda: _toggle_strip_mute(window, 0))
    _schedule(3200, "Restoring Mute on first stem...", lambda: _toggle_strip_mute(window, 0))

    # Toggle Solo on second stem (Drums) and restore
    _schedule(4500, "Toggling Solo on second stem...", lambda: _toggle_strip_solo(window, 1))
    _schedule(6200, "Restoring Solo on second stem...", lambda: _toggle_strip_solo(window, 1))

    # Adjust volume slider on first stem
    _schedule(7200, "Lowering first stem volume...", lambda: _set_strip_volume(window, 0, 55))
    _schedule(8500, "Restoring first stem volume...", lambda: _set_strip_volume(window, 0, 100))

    # Toggle Chord Cloud on/off
    _schedule(9800, "Opening Chord Cloud panel...", window._toggle_chord_cloud)
    _schedule(14000, "Closing Chord Cloud panel...", window._toggle_chord_cloud)

    # Playback transport
    _schedule(15200, "Starting playback transport...", window._on_play_pause)
    _schedule(19000, "Pausing playback transport...", window._on_play_pause)

    # Export dialog showcase
    _schedule(20500, "Opening Export dialog...", window._on_export_clicked)
    _schedule(23500, "Closing Export dialog...", _close_active_modal)

    # Return home
    _schedule(25000, "Returning to Home / Drop Zone...", lambda: window._switch_to_page(0))
    _schedule(27500, "Demo sequence complete. Stop Snipping Tool recording.", lambda: None)


def main() -> int:
    use_preview = "--preview" in sys.argv
    app = QApplication(sys.argv)
    app.setWindowIcon(create_app_icon())

    config = AppConfig()
    config.ensure_directories()

    window = MainWindow(config=config)
    window.resize(1280, 800)
    window.show()

    print("=" * 64)
    print("Stem Separator Full Automated Demo Ready")
    print("Press Win + Shift + R now to record with Snipping Tool.")
    print("Starting in 5 seconds...")
    print("=" * 64)

    def _start_demo() -> None:
        if use_preview or not TEST_AUDIO.is_file():
            reason = "--preview flag set" if use_preview else f"{TEST_AUDIO.name} not found"
            print(f"[DEMO] Loading 6-stem preview mixer ({reason})...")
            window._load_preview_mixer("6-stem")
            _run_mixer_walkthrough(window)
            return

        print(f"[DEMO] Starting real separation on {TEST_AUDIO}...")
        window._on_file_selected(str(TEST_AUDIO))

        worker = getattr(window, "_worker", None)
        if worker is not None and hasattr(worker, "finished_ok"):
            worker.finished_ok.connect(lambda _res: _run_mixer_walkthrough(window))
            worker.failed.connect(
                lambda err: (
                    print(f"[DEMO] Separation failed ({err}); falling back to preview mixer."),
                    window._load_preview_mixer("6-stem"),
                    _run_mixer_walkthrough(window),
                )
            )
        else:
            # Fallback if worker attribute isn't exposed immediately
            _schedule(5000, "Starting mixer walkthrough...", lambda: _run_mixer_walkthrough(window))

    _schedule(5000, "Launching demo sequence...", _start_demo)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
