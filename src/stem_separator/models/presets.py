"""Open-source separation presets and local weight directory helpers (SRS FR-2.3, FR-2.5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class SeparationPreset:
    """Selectable open-source stem separation preset."""

    key: str
    label: str
    model_name: str
    stems: tuple[str, ...]
    two_stems: Optional[str] = None
    description: str = ""


PRESET_2_STEM = SeparationPreset(
    key="2-stem",
    label="2-Stem (Vocals / Instrumental)",
    model_name="htdemucs",
    stems=("vocals", "no_vocals"),
    two_stems="vocals",
    description="Fast karaoke-style split isolating vocals and accompaniment.",
)

PRESET_4_STEM = SeparationPreset(
    key="4-stem",
    label="4-Stem (Vocals, Drums, Bass, Other)",
    model_name="htdemucs",
    stems=("vocals", "drums", "bass", "other"),
    two_stems=None,
    description="Balanced default HTDemucs 4-stem separation.",
)

PRESET_6_STEM = SeparationPreset(
    key="6-stem",
    label="6-Stem (Vocals, Drums, Bass, Guitar, Piano, Other)",
    model_name="htdemucs_6s",
    stems=("vocals", "drums", "bass", "guitar", "piano", "other"),
    two_stems=None,
    description="Extended HTDemucs 6-stem model adding guitar and piano.",
)

PRESETS: dict[str, SeparationPreset] = {
    PRESET_2_STEM.key: PRESET_2_STEM,
    PRESET_4_STEM.key: PRESET_4_STEM,
    PRESET_6_STEM.key: PRESET_6_STEM,
}

DEFAULT_PRESET_KEY = "4-stem"
WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".th", ".pt", ".pth", ".onnx", ".ckpt", ".safetensors"})


def get_preset(key: str) -> SeparationPreset:
    """Return a preset by key, raising KeyError if unknown."""
    if key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{key}'. Available presets: {available}")
    return PRESETS[key]


def list_local_weights(models_dir: Path) -> list[Path]:
    """List pre-downloaded open-source model weight files in the local models directory."""
    if not models_dir.exists():
        return []
    return sorted(
        p for p in models_dir.rglob("*") if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS
    )
