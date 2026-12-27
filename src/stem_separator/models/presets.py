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
SAFE_WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".onnx", ".safetensors"})
PICKLE_WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".th", ".pt", ".pth", ".ckpt"})
WEIGHT_EXTENSIONS: frozenset[str] = SAFE_WEIGHT_EXTENSIONS | PICKLE_WEIGHT_EXTENSIONS


def is_safe_weight_format(path: Path) -> bool:
    """Return True if a weight file uses a non-pickle format (safetensors/onnx)."""
    return Path(path).suffix.lower() in SAFE_WEIGHT_EXTENSIONS


def get_preset(key: str) -> SeparationPreset:
    """Return a preset by key, raising KeyError if unknown."""
    if key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{key}'. Available presets: {available}")
    return PRESETS[key]


def find_onnx_model(
    model_name: str,
    models_dir: Path,
    bundled_models_dir: Optional[Path] = None,
) -> Optional[tuple[Path, Path]]:
    """Locate an exported `(model.onnx, model.json)` pair, checking user dir then bundled dir."""
    safe_name = Path(model_name).name
    if not safe_name or safe_name != model_name:
        return None
    roots: list[Path] = [models_dir / "onnx", models_dir]
    if bundled_models_dir is not None:
        roots.extend([bundled_models_dir / "onnx", bundled_models_dir])
    for base in roots:
        onnx_path = base / f"{safe_name}.onnx"
        meta_path = base / f"{safe_name}.json"
        if onnx_path.is_file() and meta_path.is_file():
            return onnx_path.resolve(), meta_path.resolve()
    return None


def list_local_weights(models_dir: Path, safe_only: bool = False) -> list[Path]:
    """List pre-downloaded open-source model weight files in the local models directory.

    Args:
        models_dir: Directory to scan recursively.
        safe_only: When True, exclude pickle-based formats (.pt/.pth/.th/.ckpt).
    """
    if not models_dir.exists():
        return []
    allowed = SAFE_WEIGHT_EXTENSIONS if safe_only else WEIGHT_EXTENSIONS
    return sorted(
        p for p in models_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )
