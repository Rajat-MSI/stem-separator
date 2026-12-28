"""Application-wide configuration and local directory paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

APP_NAME = "Stem Separator"
APP_VERSION = "0.1.1"

# Audio ingestion constraints (SRS FR-1.2, FR-1.4)
MAX_DURATION_SECONDS = 480.0  # 8 minutes strict ceiling
MAX_INPUT_FILE_BYTES = 500 * 1024 * 1024  # 500 MiB safety cap
INTERNAL_SAMPLE_RATE = 44100
INTERNAL_CHANNELS = 2
INTERNAL_SUBTYPE = "PCM_24"

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".aiff", ".aif", ".opus"}
)
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov"})
SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS


def default_data_dir() -> Path:
    """Return the per-user local data directory for cache, weights, and library."""
    return Path.home() / ".stem_separator"


@dataclass
class AppConfig:
    """Runtime configuration for offline operation."""

    data_dir: Path = field(default_factory=default_data_dir)
    max_duration_seconds: float = MAX_DURATION_SECONDS
    max_file_bytes: int = MAX_INPUT_FILE_BYTES
    sample_rate: int = INTERNAL_SAMPLE_RATE
    channels: int = INTERNAL_CHANNELS
    subtype: str = INTERNAL_SUBTYPE
    bundled_models_dir: Optional[Path] = None

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def library_dir(self) -> Path:
        return self.data_dir / "library"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "library.sqlite"

    def ensure_directories(self) -> None:
        """Create local working directories if they do not exist."""
        for path in (self.data_dir, self.cache_dir, self.models_dir, self.library_dir, self.exports_dir):
            path.mkdir(parents=True, exist_ok=True)
