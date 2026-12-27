"""Application entry point."""

from __future__ import annotations

from pathlib import Path
import sys

from stem_separator.config import APP_NAME, APP_VERSION, AppConfig


def _detect_bundled_models_dir() -> Path | None:
    """Locate ONNX models shipped alongside a frozen executable bundle."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "models_onnx")
        candidates.append(Path(sys.executable).resolve().parent / "models_onnx")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def main() -> int:
    config = AppConfig(bundled_models_dir=_detect_bundled_models_dir())
    config.ensure_directories()

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(f"{APP_NAME} v{APP_VERSION} initialized (CLI mode — PySide6 not installed).")
        print("Install the desktop UI with: pip install PySide6 sounddevice")
        return 0

    from stem_separator.ui.main_window import MainWindow
    from stem_separator.ui.widgets import create_app_icon

    app = QApplication(sys.argv)
    app.setWindowIcon(create_app_icon())
    window = MainWindow(config=config)
    if "--preview" in sys.argv:
        window._load_preview_mixer()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
