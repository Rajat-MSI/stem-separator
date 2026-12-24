"""Application entry point."""

from __future__ import annotations

from stem_separator.config import APP_NAME, APP_VERSION, AppConfig


def main() -> int:
    config = AppConfig()
    config.ensure_directories()
    print(f"{APP_NAME} v{APP_VERSION} initialized.")
    print(f"Data directory: {config.data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
