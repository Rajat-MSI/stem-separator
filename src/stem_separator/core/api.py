"""UI-agnostic core API facade for desktop and future mobile clients (SRS Phase 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from stem_separator.audio.exporter import export_all_stems, export_mixed_track
from stem_separator.audio.ingestion import IngestedTrack, ingest_audio
from stem_separator.audio.mixer import MultiTrackMixer
from stem_separator.config import AppConfig
from stem_separator.core.hardware import ComputeDevice, detect_compute_device
from stem_separator.core.separator import ProgressCallback, SeparationResult, StemSeparator
from stem_separator.models.presets import DEFAULT_PRESET_KEY
from stem_separator.storage.library import ProjectLibrary, ProjectRecord


class StemSeparatorService:
    """High-level offline service facade decoupling core logic from the desktop UI."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        prefer_gpu: bool = True,
    ) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.device: ComputeDevice = detect_compute_device(prefer_gpu=prefer_gpu)
        self.separator = StemSeparator(config=self.config, device=self.device)
        self.mixer = MultiTrackMixer(sample_rate=self.config.sample_rate)
        self.library = ProjectLibrary(self.config.db_path)

    def ingest(self, source_path: str | Path) -> IngestedTrack:
        return ingest_audio(source_path, config=self.config)

    def separate(
        self,
        ingested: IngestedTrack,
        preset_key: str = DEFAULT_PRESET_KEY,
        on_progress: Optional[ProgressCallback] = None,
    ) -> SeparationResult:
        return self.separator.separate(
            ingested.cached_wav_path,
            preset_key=preset_key,
            on_progress=on_progress,
        )

    def save_to_library(self, ingested: IngestedTrack, result: SeparationResult) -> ProjectRecord:
        return self.library.save_project(
            title=ingested.source_path.stem,
            source_path=ingested.source_path,
            stem_dir=result.output_dir,
            preset_key=result.preset_key,
            duration_seconds=ingested.duration_seconds,
        )

    def export_mix(self, output_path: str | Path, fmt: str = "wav24") -> Path:
        return export_mixed_track(self.mixer, output_path, fmt=fmt)

    def export_stems(
        self,
        stem_paths: Mapping[str, str | Path],
        output_dir: str | Path,
        fmt: str = "wav24",
    ) -> dict[str, Path]:
        return export_all_stems(stem_paths, output_dir, fmt=fmt)
