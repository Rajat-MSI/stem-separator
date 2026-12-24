"""Application entry point."""

from __future__ import annotations

import sys

from stem_separator.config import APP_NAME, APP_VERSION, AppConfig


def main() -> int:
    config = AppConfig()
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
